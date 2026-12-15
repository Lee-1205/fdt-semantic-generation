"""V574 Fields and loss, isolated from private weight loaders and D."""
import torch
from torch import nn
from torch.nn import functional as F
DIMS=(3,3,4,8,4,5,6,2,3,4,3,5)
ARMS=['ce','balance','contrast']
class Fields(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin=nn.Sequential(nn.Linear(224,80),nn.LayerNorm(80),nn.GELU())
        self.local=nn.Sequential(nn.Conv1d(80,80,3,padding=1),nn.GELU(),nn.Conv1d(80,80,3,padding=1))
        self.gate=nn.Linear(80,12)
        self.proj=nn.Linear(80,80)
        self.shift=nn.Parameter(torch.randn(12,80)*.12)
        self.key=nn.Linear(80,32)
        self.val=nn.Linear(80,32)
        self.norm=nn.LayerNorm(80)
        self.after=nn.Sequential(nn.Linear(64,80),nn.LayerNorm(80),nn.GELU())
        self.weight=nn.Parameter(torch.randn(12,80,8)*.04)
        self.bias=nn.Parameter(torch.zeros(12,8))
        self.register_buffer('mask',torch.arange(8)[None]>=torch.tensor(DIMS)[:,None])
    def decode(self,kp,kc):
        z=self.after(torch.cat([kp,kc],-1))
        return (torch.einsum('ndh,dhk->ndk',z,self.weight)+self.bias).masked_fill(self.mask,-1e4)
    def forward(self,x,valid,bank,extra=False):
        u=self.lin(x)*valid[:,:,None]
        u=(u+self.local(u.transpose(1,2)).transpose(1,2))*valid[:,:,None]
        a=self.gate(u).masked_fill(~valid[:,:,None],-1e4).softmax(1)
        h=self.norm(a.transpose(1,2)@self.proj(u)+self.shift)
        logits=8*F.normalize(self.key(h),dim=2)@F.normalize(bank.anchor,dim=1).T
        top,idx=logits.topk(8,-1)
        mu=(top-2).sigmoid()
        w=mu/mu.sum(-1,keepdim=True)
        kp=F.normalize((w[:,:,:,None]*bank.prior[idx]).sum(2),dim=-1)
        # Each sentence owns its memory. No residual connection from a pool to readout.
        offset=idx+torch.arange(len(x))[:,None,None]*1024
        val=self.val(h)
        block=torch.cat([val,torch.ones_like(val[:,:,:1])],-1)
        writes=mu[:,:,:,None]*block[:,:,None,:]
        mem=x.new_zeros(len(x)*1024,33)
        mem.index_add_(0,offset.flatten(),writes.flatten(0,2))
        m=mem[offset]
        kc=F.normalize((w[:,:,:,None]*m[:,:,:,:32]/m[:,:,:,32:].clamp_min(1e-8)).sum(2),dim=-1)
        result=self.decode(kp,kc)
        if extra:
            return result,idx,w,kp,kc,a
        return result,logits,idx,w,kp,kc

def objective(model,x,v,bank,y,importance,arm):
    out,logits,idx,w,kp,kc=model(x,v,bank)
    ce=F.cross_entropy(out.flatten(0,1),y.flatten())
    # Forward uses actual normalized top-eight load. Backward uses a dense temperature surrogate.
    # Each field has equal expected mass, each category within its field receives inverse-frequency weight.
    weight=importance[torch.arange(12)[None],y]
    weight=weight/weight.sum()
    sparse=logits.new_zeros(1024).scatter_add_(0,idx.flatten(),(weight[:,:,None]*w.detach()).flatten())
    smooth=torch.einsum('bd,bda->a',weight,(logits/.50).softmax(-1))
    p=(sparse+(smooth-smooth.detach()))*.99+.01/1024
    kl=(p*(1024*p).log()).sum()
    z=torch.cat([kp,kc],-1).reshape(-1,4,12,64)
    z=F.normalize(z,dim=-1)
    target=y.view(-1,4,12)
    dist=1-(z[:,0:1]*z[:,1:]).sum(-1)
    different=target[:,0:1]!=target[:,1:]
    assert not different[:,0].any() and different[:,1:].any(2).all()
    pos=dist[:,0].mean()
    margin=F.relu(.45+dist[:,0:1]-dist[:,1:])[different[:,1:]].mean()
    loss=ce+(.08*kl if arm>0 else 0)+(.3*(pos+margin) if arm==2 else 0)
    return loss,[float(q.detach())for q in (ce,kl,pos,margin)],int((out.argmax(-1)==y).all(1).sum())

