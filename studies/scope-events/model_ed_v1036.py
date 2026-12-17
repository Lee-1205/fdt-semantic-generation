"""Contextual encoder and learned independent English decoder. No raw text or source indices in decode()."""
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
        self.dynamic=nn.Parameter(torch.zeros(2,12,6))
        self.words=nn.Parameter(.06*torch.randn(2,6,12,129))
        for key in ['value','mid','margin']:
            self.register_buffer(key,torch.tensor(evidence[key],dtype=torch.float32))
    def read(self,x):
        # Translation-equivariant lexical window, no parser roles, split points or absolute embeddings.
        pad=x[:,:,-128:].abs().sum(2)==0
        u=self.embed(x)*~pad[:,:,None]
        v=F.pad(u,(0,0,2,2))
        u=u+self.near(torch.cat([v[:,i:i+x.size(1)]for i in range(5)],-1))
        for block in self.blocks:u=block(u,pad)
        logits=self.tag(u)
        score=logits.log_softmax(-1).masked_fill(pad[:,:,None],-1.e4)
        return pad,u,logits,score
    def encode(self,x,mode=None):
        pad,u,logits,score=self.read(x)
        k=mode or self.arm
        at=torch.arange(x.size(1),device=x.device)
        # Distribution on a learned cut. Neither arm is given the cut label at inference.
        boundary=(score[:,:,7]*2.).softmax(1)
        if k=='cut':
            right=boundary@((at[:,None]<at[None,:]).to(u))
        else:
            right=(3.*(at[None,:]-(~pad).sum(1,keepdim=True)*.5+.5)).sigmoid()
        scope=torch.stack((1.-right,right),1).clamp(0,1)
        return self.bind(x,u,logits,score,scope,boundary)
    def bind(self,x,u,logits,score,scope,boundary):
        loc=(score[:,:,1:7].transpose(1,2)[:,None,:,:]+torch.log(scope[:,:,None,:]+1.e-8))*2.0
        att=loc.softmax(-1)
        slots=unit(att[:,:,:5]@x[:,None,:,-128:])
        act=self.act((att[:,:,5]@u))
        sim=(x[:,:,:96]@self.value.T).amax(2)
        flip=((sim-self.mid)*14./self.margin).sigmoid()
        p=.5-.5*torch.prod(1.-2.*flip[:,None,:]*scope,dim=2)
        pol=torch.stack([1.-p,p],2)
        return (slots,act.softmax(2),pol),(loc,act,pol,logits,boundary)
    def decode(self,z):
        slots,act,pol=z
        beta=(pol.unsqueeze(-1)*act.unsqueeze(-2)).flatten(-2)
        lex=unit((beta@self.words.reshape(12,-1)).reshape(*pol.shape[:2],12,129))
        gate=((pol@self.dynamic.view(2,-1)).reshape(*pol.shape[:2],12,6)*9).softmax(-1)
        return unit(gate[:,:,:,:5]@F.pad(slots,(0,1))+gate[:,:,:,5:]*lex)
    def forward(self,x):
        z,h=self.encode(x)
        return self.decode(z),h,z

def objective(v,h,role,aux,y,T):
    loc,act,pol,tag,cut=h
    seg=F.cross_entropy(tag.flatten(0,1),role.flatten())
    meaning=F.cross_entropy(act.reshape(-1,6),aux[:,:,0].flatten())
    # Direct signed measurement. No gold polarity fed to encoder or decoder.
    loss=F.nll_loss(pol.reshape(-1,2).clamp_min(1.e-6).log(),aux[:,:,1].flatten())
    dots=(v*T[y.clamp_min(0)]).sum(-1)
    lang=((1-dots)*(y>=0)).sum()/(y>=0).sum()
    return 2*seg+meaning+.25*loss+3*lang,torch.stack([seg,meaning,loss,lang])

def readout(v,T):
    # All 199,998 mergeable tokens plus an EOS column at each position.
    answer=[]
    for rows in v.flatten(0,2).split(256):
        prob=rows@T.T
        assert prob.isfinite().all()
        answer.append(prob.argmax(1))
    return torch.cat(answer).reshape(*v.shape[:3])
