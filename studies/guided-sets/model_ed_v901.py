"""V901. Fuzzy sets with a compiled seed and a trainable residual. Exact is absent.
Inputs: word-form codes, row mask. No run-time lexicon, reference or tag channel.
"""
import torch
from torch import nn
from torch.nn import functional as F

def compile_prior(ix,w,parent):
    # Sum by general hub, ignoring residual slot padding. CPU once, no sense ranking.
    q=torch.zeros(len(ix),40)
    q.scatter_add_(1,parent[ix],w)
    return q

class Sets(nn.Module):
    def __init__(self,ntrain,arm):
        super().__init__()
        self.arm=arm
        self.res=nn.Parameter(torch.zeros(ntrain+1,40))
        self.style=nn.Embedding(ntrain+1,32,padding_idx=0)
        self.values=nn.Parameter(torch.randn(1024,32)*.35)
        self.reduce=nn.Sequential(nn.Linear(104,64),nn.LayerNorm(64),nn.GELU())
        self.shared=nn.Sequential(nn.Linear(64*6,160),nn.LayerNorm(160),nn.GELU(),
                                  nn.Linear(160,88))
        self.sense=nn.Linear(64,48)
        self.combine=nn.Linear(48,40,bias=False)
    def forward(self,ids,mask,bank,mode='normal'):
        # bank is frozen model state. Take the same route for all sites.
        address,q0,sub,wt,parent=bank
        a=address[ids]
        seed=q0[ids]
        if self.arm=='plain' or mode=='off':
            seed=seed*0.
        if mode=='withheld':
            seed=seed*(a!=0)[...,None]
        bias=(1+36*seed).log()
        logits=self.res[a]*(a!=0)[...,None]+bias
        p=logits.softmax(-1)
        # Allocate half of seeded class mass to its observed fine members,
        # leaving all unseeded mass on general hubs. No target in this route.
        h=sub[ids];coarse=parent[h]
        den=seed.gather(-1,coarse)
        f=.5*wt[ids]*(h>=40)*(den>0)/den.clamp_min(1.e-6)
        val=self.values
        detail=F.embedding(h,val)-F.embedding(coarse,val)
        detail=(detail*(f*p.gather(-1,coarse))[...,None]).sum(-2)
        also=torch.cat([self.style(a),p,p@val[:40]+detail],-1)
        z=self.reduce(also)*mask.unsqueeze(-1)
        u=F.pad(z,(0,0,2,2))
        # K_C reads other members; center is a query, never one of its own neighbors.
        n=z.shape[1]
        left,right,before,after=[u[:,2+i:2+i+n]for i in (-1,1,-2,2)]
        remote=(z.sum(1,keepdim=True)-z)/(mask.sum(1)[:,None,None]-1).clamp_min(1).sqrt()
        kc=self.shared(torch.cat([left,right,before,after,remote,(left+right)*.5],-1))
        evidence=kc[...,:40]+self.combine(kc[...,40:]*self.sense(z))
        if mode=='zero_context':evidence=evidence*0
        out=logits+evidence
        return out,logits,h,coarse,f

def memberships(res):
    out,logits,h,coarse,f=res
    post=out.softmax(-1)
    fine=f*post.gather(-1,coarse)
    # subindices can repeat when padded, their mass is then zero.
    broad=post-(F.one_hot(coarse,40).to(post)*fine[...,None]).sum(-2)
    return broad,fine
