"""V890. Separate form and semantic realization. No token IDs, scope tags or gold at inference."""
from torch import nn
from torch.nn import functional as F
import torch,math
def unit(x):return F.normalize(x,dim=-1)
def block(d,n):return nn.Sequential(nn.Linear(d,n),nn.LayerNorm(n),nn.GELU())
class Factor(nn.Module):
    def __init__(self,K,V,arm):
        super().__init__()
        self.arm=arm
        self.K=nn.Parameter(unit(K).clone())
        self.V=nn.Parameter(unit(V).clone())
        self.form=nn.Sequential(block(384,256),nn.Linear(256,128))
        self.local=nn.Sequential(block(128*4,192),nn.Linear(192,128))
        self.key=nn.Linear(128,128,bias=False)
        self.word=nn.Linear(128,40)
        self.near=nn.Linear(128,40)
        self.roles=nn.Sequential(block(128*3,128),nn.Linear(128,6))
        self.attr=nn.Linear(128,2)
        self.speak=nn.Parameter(torch.randn(2,128)*.06)
    def verbalize(self,meaning):
        return unit(meaning@unit(self.speak))
    def forward(self,h,mask):
        # The new prior has no positional input. The contextual store excludes self.
        p,c=h.split([128,256],-1)
        x=torch.cat([unit(p),unit(c)],-1)*11
        q=unit(self.form(x))
        scores=q@unit(self.K).T
        top,ix=scores.topk(8,-1)
        weights=(top*14).softmax(-1)*mask[...,None]
        rho=torch.zeros_like(scores).scatter(-1,ix,weights)
        kp=unit(rho@unit(self.V))
        n=mask.size(1)
        r=torch.arange(n,device=h.device)
        delta=r[None,:]-r[:,None]
        d=delta.abs().float()
        keep=mask[:,None,:]&(delta!=0)
        pad=F.pad(kp,(0,0,2,2))
        u,v,w,t=[pad[:,2+i:2+i+n]for i in (-2,-1,1,2)]
        local=self.local(torch.cat([u,v,w,t],-1))
        # Center-independent query and values for predicting the natural semantic field.
        aff=unit(local)@unit(self.key(kp)).transpose(1,2)
        def attend(score,valid):
            if self.arm=='uniform':score=score*0
            return score.masked_fill(~valid,-1e5).softmax(-1)*valid
        access=attend(7*aff-1.5*torch.log1p(d),keep)
        kc=access@kp
        lexical=self.word(kp*11)
        neighbor=self.near(unit(local+kc*5)*11)
        semantic=lexical+neighbor
        # Ordered attribute roles and reference. Indices here are learned role channels.
        role=self.roles(torch.cat([kp,local*.12,kc],-1)*11)
        attr=self.attr(kp*11)
        attributes=attr.softmax(-1)
        # Squash role scores before pooling to limit sensitivity to absolute confidence.
        lp=role.log_softmax(-1)
        def bind(values,strength,valid):
            score=4*strength[:,None,:]-2.5*torch.log1p(d)
            m=attend(score,valid)
            return m@values,m
        past=keep&(delta<0)
        a,wa=bind(attributes,lp[...,1],past)
        b,wb=bind(attributes,lp[...,2],past)
        address=lp[...,3:5].softmax(-1)
        ref,wr=bind(address,lp[...,3:5].logsumexp(-1),keep)
        meaning=a*ref[:,:,:1]+b*ref[:,:,1:]
        return dict(main=semantic,lex=lexical,context=neighbor,rho=rho,ix=ix,weights=weights,
            role=role,attr=attr,meaning=meaning,read1=wa,read2=wb,ref=wr,kp=kp,kc=kc,first=a,second=b,selector=ref)
