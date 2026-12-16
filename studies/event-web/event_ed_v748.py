"""Bidirectional residual event encoder, attention over context and soft event membership.
No positional or lexical side channel to the language decoder.
"""
import torch, math
from torch import nn
from compact_ed_v747 import run
from torch.nn import functional as F
from graph_ed_v604 import TYPES
from joint_ed_v627 import Joint
from edges_ed_v713 import Shape

class Layer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.a=nn.LayerNorm(d);self.b=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,d*3,bias=False,dtype=torch.bfloat16)
        self.proj=nn.Linear(d,d,bias=False,dtype=torch.bfloat16)
        self.mlp=nn.Sequential(nn.Linear(d,4*d,bias=False,dtype=torch.bfloat16),nn.GELU(approximate='tanh'),nn.Linear(4*d,d,bias=False,dtype=torch.bfloat16))
    def forward(self,x,mask,cos,sin):
        b,n,d=x.shape
        q,k,v=self.qkv(self.a(x.float()).bfloat16()).view(b,n,3,d//128,128).permute(2,0,3,1,4).unbind()
        def rope(z):
            a,c=z.chunk(2,-1)
            return z*cos+torch.cat((-c,a),-1)*sin
        y=F.scaled_dot_product_attention(rope(q),rope(k),v,attn_mask=mask[:,None,None,:])
        x=x+self.proj(y.transpose(1,2).reshape(b,n,d))
        return x+self.mlp(self.b(x.float()).bfloat16())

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
        x=self.lift(F.dropout(inp,.08,self.training)).bfloat16()
        n=mask.size(1)
        t=torch.arange(n,device=mask.device)[:,None]
        phase=(t*torch.exp(-math.log(10000.)*torch.arange(64,device=mask.device)/64)).repeat(1,2)
        cos=phase.cos().to(x.dtype);sin=phase.sin().to(x.dtype)
        x=run(self.layers,x,mask,cos,sin,self.training)
        q,k,v=self.bind(self.out(x.float())).chunk(3,-1)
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

def prepare(route,shape,base,x,mask,edge):
    with torch.no_grad():
        x,_=shape(x,mask,edge)
        f=base(x,mask)
        code=route.encode(x,mask,f)
        a,p,c,h,_=code
        z=torch.cat([x,f[-1],p,c,h],-1)
        assert z.size(-1)==368
        return code,z

def cost_terms(a,l,o,t):
    b,h,p=t.unbind(2)
    distance=torch.arange(1,t.size(1)+1,device=a.device)
    far=(b>0)&((b-distance).abs()>=5)
    def ce(z,y):return F.cross_entropy(z.transpose(1,2),y,ignore_index=-1,reduction='none')
    head=ce(a,b)
    return torch.stack([head.sum(),ce(l,h).sum(),ce(o,p).sum(),(head*far).sum()])

def scales(t):
    b,h,p=t.unbind(2)
    ids=torch.arange(1,t.size(1)+1)
    return torch.tensor([1.,1.,.25,.25])/torch.stack([b.ge(0).sum(),h.ge(0).sum(),p.ge(0).sum(),((b>0)&((b-ids).abs()>=5)).sum()]).clamp_min(1)

def parts(mask,limit):
    lengths=mask.sum(1)
    assert 0<lengths.min() and lengths.max()<=limit
    order=lengths.argsort(descending=True,stable=True)
    j=0
    while j<len(order):
        n=int(lengths[order[j]])
        step=limit//n
        yield order[j:j+step],n
        j+=step
