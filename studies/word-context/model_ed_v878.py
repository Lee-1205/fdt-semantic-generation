"""V878. Directed context, sparse persistent prior and sentence-local fuzzy reads.
No contextualized backbone states, teacher spans, examples or POS at inference.
Compare soft memory reads with uniform address weights at fixed lexical frequency.
"""
import torch
from torch import nn
from torch.nn import functional as F
from model_ed_v821 import batches,unit

ARMS=['diffuse','uniform','diffuse_aux','uniform_aux']

class Sense(nn.Module):
    def __init__(self,K,V,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.form=nn.Sequential(nn.Linear(128,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,128))
        self.context=nn.Sequential(nn.Linear(128*6,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.18),nn.Linear(384,128))
        self.writer=nn.Sequential(nn.Linear(128,128),nn.LayerNorm(128))
        self.value=nn.Linear(128,128,bias=False)
        self.cl=nn.Parameter(torch.randn(40,128))
        self.bias=nn.Parameter(torch.zeros(40))
        self.K=nn.Parameter(unit(K).clone())
        self.V=nn.Parameter(unit(V).clone())
    def route(self,u,mask):
        top,ix=(u@unit(self.K).T).topk(8,dim=-1)
        mass=(top*14).softmax(-1)*mask.unsqueeze(-1)
        return torch.zeros((*mask.shape,1024),device=u.device).scatter(-1,ix,mass),ix,mass
    @staticmethod
    def window(x,mask):
        b,n,d=x.shape
        z=F.pad(x*mask[:,:,None],(0,0,6,6))
        def delta(k):return z[:,6+k:6+k+n]
        return torch.cat([delta(-1),delta(1),delta(-2),delta(2),
            sum(delta(-i) for i in range(3,7))*.5,sum(delta(i) for i in range(3,7))*.5],dim=-1)
    def encode(self,h,mask):
        x=h[:,:,:128].float()*11.
        assert x.shape[-1]==128 and h.size(2)==129
        lex=unit(self.form(x))
        ctx=unit(self.context(self.window(x,mask)))
        c=h[:,:,128:].float()
        strength=c/(c+3.)
        q=unit(ctx+lex*strength)
        rho,ix,mass=self.route(q,mask)
        kp=unit(rho@unit(self.V))
        # Each neighbor writes under a token-local distribution over all anchors.
        # Read the same-sentence slots with the current position strictly excluded.
        k=unit(self.writer(x))
        # Normalized soft writes for Kc. A uniform control preserves distance and values.
        writer=(12*(k@unit(self.K).T)).softmax(-1)
        if self.arm.startswith('uniform'):
            writer=writer*0.+1./1024.
        n=mask.size(1)
        i=torch.arange(n,device=q.device)
        gap=(i[:,None]-i[None,:]).abs().float()
        keep=(gap>0)[None]&mask[:,None,:]&mask[:,:,None]
        affinity=(rho@writer.transpose(1,2))*keep
        weighted=affinity*1024/(1+gap[None]/4)
        payload=unit(self.value(k))
        kc=(weighted@payload)/(weighted.sum(-1,keepdim=True)+1.0)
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
