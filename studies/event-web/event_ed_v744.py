"""Bidirectional residual event encoder, attention over context and soft event membership.
No positional or lexical side channel to the language decoder.
"""
import torch, math
from torch import nn
from torch.nn import functional as F
TYPES=range(45)

class Layer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.a=nn.LayerNorm(d);self.b=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,d*3,bias=False)
        self.proj=nn.Linear(d,d,bias=False)
        self.mlp=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(approximate='tanh'),nn.Linear(4*d,d,bias=False))
    def forward(self,x,mask,cos,sin):
        b,n,d=x.shape
        q,k,v=self.qkv(self.a(x)).view(b,n,3,d//128,128).permute(2,0,3,1,4).unbind()
        def rope(z):
            a,c=z.chunk(2,-1)
            return z*cos+torch.cat((-c,a),-1)*sin
        y=F.scaled_dot_product_attention(rope(q),rope(k),v,attn_mask=mask[:,None,None,:])
        x=x+self.proj(y.transpose(1,2).reshape(b,n,d))
        return x+self.mlp(self.b(x))

class Events(nn.Module):
    def __init__(self,d=1536,L=15):
        super().__init__()
        self.lift=nn.Sequential(nn.Linear(368,d),nn.LayerNorm(d))
        self.layers=nn.ModuleList(Layer(d)for _ in range(L))
        self.out=nn.LayerNorm(d)
        self.bind=nn.Linear(d,128*3)
        self.pool=nn.Sequential(nn.Linear(256,256),nn.LayerNorm(256),nn.GELU())
        self.child=nn.Linear(256,128);self.head=nn.Linear(256,128)
        self.root=nn.Linear(256,1)
        self.pos=nn.Linear(256,18)
        self.role=nn.Sequential(nn.Linear(256*3,256),nn.GELU(),nn.Linear(256,len(TYPES)))
        for h in (self.head,self.root,self.pos,self.role[-1]):
            nn.init.zeros_(h.weight);nn.init.zeros_(h.bias)
    def encode(self,inp,mask,arc,pos):
        x=self.lift(F.dropout(inp,.08,self.training))
        n=mask.size(1)
        t=torch.arange(n,device=mask.device)[:,None]
        phase=(t*torch.exp(-math.log(10000.)*torch.arange(64,device=mask.device)/64)).repeat(1,2)
        cos=phase.cos().to(x.dtype);sin=phase.sin().to(x.dtype)
        for layer in self.layers:
            x=layer(x,mask,cos,sin)
        q,k,v=self.bind(self.out(x)).chunk(3,-1)
        # Possible governors receive a normalized, differentiable summary of their dependents.
        scores=(q@k.transpose(1,2)).float()/math.sqrt(128)
        mass=(scores+arc[:,:,1:].clamp(-12,12)*.45).masked_fill(~mask[:,None],-1e4).softmax(-1)
        mass=mass*mask[:,:,None]
        group=(mass.transpose(1,2)@v).float()/mass.sum(1).clamp_min(.1).unsqueeze(-1)
        g=self.pool(torch.cat((v,group.to(v.dtype)),-1))
        logits=(self.child(g)@self.head(g).transpose(1,2)).float()/math.sqrt(128)
        delta=torch.cat((self.root(g).float(),logits),2)
        return (arc+delta.masked_fill(arc<=-9999,0),pos+self.pos(g).float(),g)
    def read(self,z,i):
        p=F.pad(z,(0,0,1,0)).gather(1,i.unsqueeze(-1).expand_as(z))
        return self.role(torch.cat((z,p,z*p),-1)).float()

