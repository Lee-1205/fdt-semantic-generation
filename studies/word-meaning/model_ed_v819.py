"""V819. Sentence adapter -> sparse word sense groups. No gold spans, lemmas,
reference tokens or POS accepted by the model. No text decoding in this branch."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def unit(t):return F.normalize(t,dim=-1)
class Sense(nn.Module):
    def __init__(self,K,V,arm):
        super().__init__()
        self.arm=arm
        self.lift=nn.Sequential(nn.Linear(1536,192),nn.LayerNorm(192))
        self.att=nn.Linear(192,3*192,bias=False)
        self.add=nn.Linear(192,192,bias=False)
        self.res=nn.LayerNorm(192)
        self.mlp=nn.Sequential(nn.Linear(192,256),nn.GELU(),nn.Linear(256,192))
        self.q=nn.Linear(192,128,bias=False)
        self.cl=nn.Parameter(torch.randn(40,128))
        self.bias=nn.Parameter(torch.zeros(40))
        self.K=nn.Parameter(unit(K).clone(),requires_grad=arm in ('fuzzy','permuted'))
        self.V=nn.Parameter(unit(V).clone(),requires_grad=arm!='direct')
    def encode(self,h,mask):
        x=self.lift(F.dropout(h.float(),.12,self.training))
        b,n,d=x.shape
        q,k,v=self.att(x).view(b,n,3,4,48).permute(2,0,3,1,4).unbind()
        i=torch.arange(n,device=h.device)
        rel=(i[:,None]-i[None,:]).float()
        bias=-(rel.abs()[None]/torch.tensor([1.,4.,12.,64.],device=h.device)[:,None,None])
        logits=(q@k.transpose(2,3))/math.sqrt(48)+bias
        y=logits.masked_fill(~mask[:,None,None,:],-1e4).softmax(-1)@v
        x=self.res(x+self.add(y.transpose(1,2).reshape_as(x)))
        q=unit(self.q(x+self.mlp(x)))
        scores=q@unit(self.K).T
        top,ix=scores.topk(8,-1)
        mass=(top*14).softmax(-1)*mask[:,:,None]
        rho=torch.zeros_like(scores).scatter(-1,ix,mass)
        # Kp values only through 8 nonzero memberships. Kc is reset for each sentence.
        kp=unit(rho@unit(self.V))
        slots=(rho.transpose(1,2)@q)/rho.sum(1).clamp_min(1e-6)[:,:,None]
        kc=unit(rho@slots)
        return q,kp,kc,ix,mass
    def decode(self,z):
        return unit(z)@unit(self.cl).T*18+self.bias
    def forward(self,h,mask):
        q,kp,kc,ix,mass=self.encode(h,mask)
        z=unit(kp+kc) if self.arm!='direct' else q
        return self.decode(z),self.decode(q),self.decode(kp),self.decode(kc),ix,mass,q,z

def batches(lengths):
    import random
    rand=random.Random(1623);out=[]
    for _ in range(10):
        rows=list(range(2436))
        rand.shuffle(rows)
        rows.sort(key=lambda r:lengths[r]//8)
        parts=[rows[i:i+48]for i in range(0,len(rows),48)]
        rand.shuffle(parts)
        assert len(parts)==51 and sorted(sum(parts,[]))==list(range(2436))
        out.extend(parts)
    return out
