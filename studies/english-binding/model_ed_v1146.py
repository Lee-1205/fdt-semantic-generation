"""V1146. Predict directed events in a full sentence of shared fuzzy components.
Scores are defined for all sites. No verb mask, token ID, surface lookup or supplied parse.
"""
import torch
from torch import nn
from torch.nn import functional as F

def relative(n,x):
    i=torch.arange(n,device=x.device)
    d=i[None,:]-i[:,None]
    ids=d.abs().clamp(max=12)
    ids=ids+(d.abs()>15).long()+(d.abs()>24).long()+(d.abs()>40).long()+(d.abs()>80).long()
    return (ids*d.sign()+16).unsqueeze(-1).eq(torch.arange(33,device=x.device)).to(x.dtype)

class Context(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.a=nn.LayerNorm(h)
        self.qkv=nn.Linear(h,h*3,bias=False)
        self.offset=nn.Linear(33,4,bias=False)
        self.proj=nn.Linear(h,h)
        self.ff=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2),nn.GELU(),nn.Dropout(.12),nn.Linear(2*h,h))
        self.drop=nn.Dropout(.12)
    def forward(self,x,mask,rel):
        b,n,h=x.shape
        q,k,v=self.qkv(self.a(x)).reshape(b,n,3,4,h//4).permute(2,0,3,1,4).unbind()
        score=(q@k.transpose(-1,-2))*((h//4)**-.5)+self.offset(rel).permute(2,0,1)
        score=score.masked_fill(~mask[:,None,None,:],-1e4)
        head=self.drop(score.softmax(-1))@v
        x=x+self.drop(self.proj(head.transpose(1,2).reshape(b,n,h)))
        return (x+self.drop(self.ff(x)))*mask.unsqueeze(-1)

class Binding(nn.Module):
    def __init__(self,arm,h=160):
        super().__init__()
        self.arm=arm
        self.gram=nn.Linear(49,h,bias=False)
        self.prior=nn.Linear(192,h,bias=False)
        self.context=nn.Linear(96,h,bias=False)
        self.mix=nn.LayerNorm(h)
        self.local=nn.Conv1d(h,h,5,padding=2)
        self.blocks=nn.ModuleList(Context(h)for _ in range(2))
        self.norm=nn.LayerNorm(h)
        self.drop=nn.Dropout(.18)
        self.event=nn.Linear(h,1)
        self.factor=nn.Linear(h,6*64)
        self.bias=nn.Linear(33,3,bias=False)
        self.key=nn.Linear(h,3)
        self.root=nn.Linear(h,1)
        self.relation=nn.Linear(h,51)
        self.pos=nn.Linear(h,17)
    def forward(self,x,mask):
        b,n,_=x.shape
        rel=relative(n,x)
        z=self.gram(x[:,:,192:241])+self.prior(self.drop(x[:,:,:192]))+self.context(self.drop(x[:,:,241:])*2.)
        z=self.mix(z)*mask.unsqueeze(-1)
        z=(z+self.drop(F.gelu(self.local(z.transpose(1,2)).transpose(1,2))))*mask.unsqueeze(-1)
        for layer in self.blocks:z=layer(z,mask,rel)
        z=self.norm(z);y=self.drop(z)
        q,k=self.factor(y).reshape(b,n,2,3,64).permute(2,0,3,1,4).unbind()
        score=q@k.transpose(-1,-2)/8+self.bias(rel).permute(2,0,1)+self.key(y).transpose(1,2)[:,:,None,:]
        bad=torch.eye(n,dtype=torch.bool,device=z.device)|(~mask[:,None,:])
        score=score.masked_fill(bad[:,None],-1.e4)
        gov=torch.cat([self.root(y),score[:,2]],-1)
        return self.event(y).squeeze(-1),score[:,:2],gov,self.relation(y),self.pos(y)

def objective(out,mask,t,arm):
    event,role,gov,deprel,pos=out
    act=(t[:,:,0]>=0)&mask
    # Keep all negative centers, including other verbs. Fixed odds correction at readout.
    bce=F.softplus(torch.where(act,-event,event))*torch.where(act,6.,1.)
    gate=(bce*mask).sum()/(mask.sum()+5*act.sum())
    def ce(y,idx,enabled):
        n=y.size(-1)
        labels=idx.masked_fill(~enabled,-100)
        value=F.cross_entropy(y.reshape(-1,n),labels.reshape(-1),ignore_index=-100,reduction='none')
        return value.sum()/enabled.sum().clamp_min(1)
    a=ce(role[:,0],t[:,:,0],act);b=ce(role[:,1],t[:,:,1],act)
    # Governorship, label and coarse POS are supervision only. No teacher inputs.
    tree=ce(gov,t[:,:,2]+1,mask);rel=ce(deprel,t[:,:,3],mask);tag=ce(pos,t[:,:,4],mask)
    total=4*gate+a+b
    if arm=='tree':total=total+.85*tree+.55*rel+.25*tag
    return total,torch.stack([gate,a,b,tree,rel,tag]).detach()

def predict(out,mask):
    event,role,gov,rel,pos=out
    # Keep top two candidates in each role to implement distinct positions.
    ranks=role.topk(2,-1)
    return dict(logit=event[mask],indices=ranks.indices.transpose(1,2)[mask],
                scores=ranks.values.transpose(1,2)[mask],parent=gov.argmax(-1)[mask]-1,
                rel=rel.argmax(-1)[mask],pos=pos.argmax(-1)[mask])
