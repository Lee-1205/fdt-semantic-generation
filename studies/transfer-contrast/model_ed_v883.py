"""V883. Only two frozen packet channels enter a trainable fuzzy word encoder.
Readout is for semantic measurement. Class membership is never an input.
"""
import torch
from torch import nn
from torch.nn import functional as F
from model_ed_v821 import unit
ARMS=['basic','paired','uniform_basic','uniform_paired']

class Sense(nn.Module):
    def __init__(self,K,V,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.form=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,128))
        self.context=nn.Sequential(nn.Linear(384*4,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.18),nn.Linear(192,128))
        self.writer=nn.Sequential(nn.Linear(384,128),nn.LayerNorm(128))
        self.value=nn.Linear(128,128,bias=False)
        self.cl=nn.Parameter(torch.randn(40,128))
        self.bias=nn.Parameter(torch.zeros(40))
        self.K=nn.Parameter(unit(K).clone())
        self.V=nn.Parameter(unit(V).clone())
    @staticmethod
    def neighborhood(x):
        n=x.size(1)
        z=F.pad(x,(0,0,6,6))
        def delta(k):return z[:,6+k:6+k+n]
        return torch.cat([delta(-1),delta(1),sum(delta(-i)for i in range(2,7))*.45,
                          sum(delta(i)for i in range(2,7))*.45],dim=-1)
    def encode(self,h,mask):
        assert h.size(2)==384 and h.shape[:2]==mask.shape
        p,c=h.split([128,256],-1)
        x=torch.cat([unit(p),unit(c)],-1)*11*mask[:,:,None]
        lex=unit(self.form(x))
        ctx=unit(self.context(self.neighborhood(x)))
        q=unit(lex+.65*ctx)
        top,ix=(q@unit(self.K).T).topk(8,-1)
        mass=(14*top).softmax(-1)*mask[:,:,None]
        rho=top.new_zeros((*mask.shape,1024)).scatter(-1,ix,mass)
        kp=unit(rho@unit(self.V))
        k=unit(self.writer(x))
        writer=(12*(k@unit(self.K).T)).softmax(-1)
        if self.arm.startswith('uniform'):
            writer=writer*0.+1./1024.
        pos=torch.arange(mask.size(1),device=q.device)
        gap=(pos[:,None]-pos[None,:]).abs().float()
        keep=(gap>0)[None]&mask[:,None,:]&mask[:,:,None]
        weighted=(rho@writer.transpose(1,2))*keep*1024/(1+gap[None]/4)
        kc=(weighted@unit(self.value(k)))/(weighted.sum(-1,keepdim=True)+1.)
        return q,kp,kc,ix,mass,lex,ctx,rho
    def decode(self,z):
        return unit(z)@unit(self.cl).T*16+self.bias
    def forward(self,h,mask):
        q,kp,kc,ix,mass,lex,ctx,rho=self.encode(h,mask)
        z=unit(kp+kc)
        perm=unit(rho@unit(self.V.roll(341,0)))
        return (self.decode(z),self.decode(q),self.decode(kp),self.decode(kc),ix,mass,q,z,
            self.decode(lex),self.decode(ctx),lex,ctx,self.decode(perm+kc),
            self.decode(q+kc),kc.norm(dim=-1,keepdim=True))

def contrast(z,y,lemma,doc):
    # For an anchor i, average its cross-word positives. Rank each negative against that mean.
    # Weight each eligible anchor equally, independent of the number of neighbors.
    active=y>=0
    a=z[active];t=y[active];l=lemma[active];d=doc[active]
    sim=a@a.T
    same=t[:,None]==t[None,:]
    word=l[:,None]==l[None,:]
    otherdoc=d[:,None]!=d[None,:]
    pos=same & ~word & otherdoc
    # 26 noun and 14 verb classes. No noun/verb shortcut in the comparison.
    peer=(t[:,None]<26)==(t[None,:]<26)
    neg=(~same)&peer
    hard=neg&word&otherdoc
    topical=neg&~otherdoc
    mean=(sim*pos).sum(1)/pos.sum(1).clamp_min(1)
    penalty=F.softplus((sim-mean[:,None]+.10)*6.)
    def average(mask):
        ok=(mask.any(1)&pos.any(1))
        return (((penalty*mask).sum(1)/mask.sum(1).clamp_min(1))*ok).sum()/ok.sum().clamp_min(1),ok.sum()
    ordinary,n=average(neg)
    same_form,m=average(hard)
    same_doc,k=average(topical)
    return ordinary+same_form+.5*same_doc,torch.stack([n,m,k])
