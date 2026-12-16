"""V848. From fuzzy word memberships to a learned object distribution and language.
No position or teacher-class inputs at inference. The same gate is used across arms.
"""
from model_ed_v821 import Sense,unit
import torch,random
from torch import nn
from torch.nn import functional as F
class Binder(Sense):
    def __init__(self,initial,arm):
        super().__init__(initial['K'],initial['V'],arm)
        self.load_state_dict(initial,strict=True)
        self.requires_grad_(False)
        self.V.requires_grad_(arm!='locked')
        self.noun=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,3))
        self.gate=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        self.dep=nn.Linear(128,64)
        self.gov=nn.Linear(128,64)
        self.biaspos=nn.Embedding(33,1)
        nn.init.zeros_(self.biaspos.weight)
        self.local=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,3))
        self.language=nn.Linear(3,128)
    def express(self,concept):
        return unit(self.language(concept))
    def forward(self,x,mask):
        _,kp,kc,ix,wt,*_=self.encode(x,mask)
        return (*self.project(kp,kc,mask),ix,wt,kp,kc)
    def project(self,kp,kc,mask):
        z=unit(kp+kc)
        n=z.size(1)
        ixpos=torch.arange(n,device=z.device)
        gap=ixpos[None,:]-ixpos[:,None]
        noun=self.noun(z)
        dep,gov=self.dep(z),self.gov(z)
        edge=dep@gov.transpose(1,2)*16
        if self.arm=='roles':
            evidence=noun.log_softmax(-1)[:,:,:2].logsumexp(-1)
            edge=2.*unit(dep)@unit(gov).transpose(1,2)+evidence[:,None,:]
        edge=edge+self.biaspos(gap.clamp(-16,16)+16).squeeze(-1)
        # Absolute separation penalty is independent of the noun labels, side and sentence length.
        edge=edge-.5*gap.abs()
        valid=(gap!=0)[None]&mask[:,None,:]
        edge=edge.masked_fill(~valid,-1e4)
        alpha=edge.softmax(-1)*valid
        transported=alpha@noun.softmax(-1)
        private=self.local(z)
        channel=transported
        return noun,edge,self.gate(z).squeeze(-1),self.express(channel),channel,private
def vocabulary(z,table):
    return (z.bfloat16()@table.T).float()*44
def schedule():
    # 24 batches with 16 free nouns, 16 uses, 4 distractors, 2 protected senses and 2 ordinary rows.
    r=random.Random(841)
    order=[]
    for _ in range(12):
        cols=[]
        for lo,hi in [(0,384),(384,768),(768,864),(864,912),(912,960)]:
            q=list(range(lo,hi));r.shuffle(q)
            cols.append([q[i:i+(hi-lo)//24]for i in range(0,len(q),(hi-lo)//24)])
        order+=[sum(parts,[]) for parts in zip(*cols)]
    assert len(order)==288 and all(len(b)==40 for b in order)
    for i in range(0,len(order),24):assert sorted(sum(order[i:i+24],[]))==list(range(960))
    return order
