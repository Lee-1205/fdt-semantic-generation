"""Two nested operators and event arguments. D is a function of a typed record alone."""
import torch,math
from torch import nn
from torch.nn import functional as F
def unit(x):return F.normalize(x,dim=-1)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,384))
        self.out=nn.Linear(128,128)
        self.ff=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))
    def forward(self,x,pad):
        b,n=x.shape[:2]
        q,k,v=self.qkv(x).view(b,n,3,4,32).permute(2,0,3,1,4).unbind(0)
        att=((q@k.transpose(-1,-2))/math.sqrt(32)).masked_fill(pad[:,None,None,:],-1.e4).softmax(-1)
        x=x+self.out((att@v).transpose(1,2).reshape(b,n,128))
        return x+self.ff(x)
class Events(nn.Module):
    def __init__(self,arm,evidence):
        super().__init__()
        self.arm=arm
        self.embed=nn.Sequential(nn.Linear(516,128),nn.LayerNorm(128))
        self.near=nn.Sequential(nn.Linear(128*5,192),nn.GELU(),nn.Linear(192,128))
        self.blocks=nn.ModuleList([Block(),Block()])
        self.tag=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,8))
        self.act=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,6))
        self.select=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,2))
        self.modality=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,10))
        self.scope=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,3))
        self.dynamic=nn.Parameter(torch.zeros(39,16,7))
        self.words=nn.Parameter(.06*torch.randn(39,16,129))
    def features(self,x):
        if self.arm=='lex':
            x=x.clone();x[:,:,96:388]=0
        return x
    def read(self,x):
        x=self.features(x)
        pad=x[:,:,-128:].abs().sum(2)==0
        u=self.embed(x)*~pad[:,:,None]
        v=F.pad(u,(0,0,2,2))
        u=u+self.near(torch.cat([v[:,i:i+x.size(1)]for i in range(5)],-1))
        for block in self.blocks:u=block(u,pad)
        logits=self.tag(u)
        score=logits.log_softmax(-1).masked_fill(pad[:,:,None],-1.e4)
        return pad,u,logits,score
    def encode(self,x):
        pad,u,logits,score=self.read(x)
        at=torch.arange(x.size(1),device=x.device)
        boundary=(score[:,:,7]*2.).softmax(1)
        right=boundary@((at[:,None]<at[None,:]).to(u))
        scope=torch.stack((1.-right,right),1).clamp(0,1)
        return self.bind(x,u,logits,score,scope,boundary)
    def status(self,u,mask):
        z=self.select(u).transpose(1,2)[:,None,:,:]+torch.log(mask[:,:,None,:]+1.e-10)
        ctx=z.softmax(-1)@u[:,None,:,:]
        return self.modality(ctx[:,:,0]),self.scope(ctx[:,:,1])
    def bind(self,x,u,logits,score,scope,boundary):
        loc=(score[:,:,1:7].transpose(1,2)[:,None,:,:]+torch.log(scope[:,:,None,:]+1.e-8))*2.
        att=loc.softmax(-1)
        slots=unit(att@x[:,None,:,-128:])
        act=self.act(att[:,:,5]@u)
        mask=scope*(x[:,:,-128:].abs().sum(-1)>0)[:,None,:]
        op,neg=self.status(u,mask)
        return (slots,act,op,neg),(loc,act,op,neg,logits,boundary)
    @staticmethod
    def choose(x):
        return F.one_hot(x.argmax(-1),x.shape[-1]).to(x)
    def decode(self,z):
        slots,act,op,neg=z
        # The only categorical information D receives is the discrete prediction.
        a,k,n=[self.choose(t)for t in (act,op,neg)]
        fact=(a.unsqueeze(-2)*n[...,:2,None])*k[...,0,None,None]
        modal=k[...,1:,None]*n[...,None,:]
        beta=torch.cat([fact.flatten(-2),modal.flatten(-2)],-1)
        lex=unit((beta@self.words.flatten(1)).reshape(*k.shape[:2],16,129))
        gate=((beta@self.dynamic.flatten(1)).reshape(*k.shape[:2],16,7)*9.).softmax(-1)
        return unit(gate[...,:6]@F.pad(slots,(0,1))+gate[...,6:]*lex)
    def forward(self,x):
        z,h=self.encode(x)
        return self.decode(z),h,z

def objective(v,h,role,aux,y,T):
    loc,act,op,neg,tag,cut=h
    seg=F.cross_entropy(tag.flatten(0,1),role.flatten())
    def ce(x,j):return F.cross_entropy(x.flatten(0,1),aux[:,:,j].flatten())
    meaning=ce(act,3)
    status=ce(op,0)+ce(neg,1)
    dots=(v*T[y.clamp_min(0)]).sum(-1)
    lang=((1-dots)*(y>=0)).sum()/(y>=0).sum()
    return 2*seg+meaning+status+3*lang,torch.stack([seg,meaning,status,lang])

def readout(v,T):
    # All 199,998 mergeable tokens plus an EOS column at each position.
    answer=[]
    for rows in v.flatten(0,2).split(256):
        prob=rows@T.T
        assert prob.isfinite().all()
        answer.append(prob.argmax(1))
    return torch.cat(answer).reshape(*v.shape[:3])
