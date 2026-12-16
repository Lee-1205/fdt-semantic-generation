"""V830. Supervised contextual meaning -> unrestricted token logits.
Constant alternative-expression task, fixed encoder base. No candidate list at inference.
"""
from model_ed_v821 import Sense,unit
import torch,random,math
from torch import nn
from torch.nn import functional as F

class Language(Sense):
    def __init__(self,K,V,arm,initial):
        super().__init__(K,V,arm)
        self.load_state_dict(initial,strict=True)
        self.edit=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.GELU(),nn.Linear(128,1))
        self.word=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))
    def states(self,x,mask):
        q,kp,kc,ix,rho,lex,ctx=self.encode(x,mask)
        if self.arm=='lexical':kc=kc*0
        return kp,kc,ix,rho
    def readout(self,kp,kc):
        z=unit(kp+kc)
        return self.decode(z),self.edit(z).squeeze(-1),unit(self.word(z)),z
    def forward(self,x,mask):
        kp,kc,ix,rho=self.states(x,mask)
        return (*self.readout(kp,kc),kp,kc,ix,rho)

def vocabulary(z,table):
    return (z.bfloat16()@table.T).float()*44

def make_order(labels):
    r=random.Random(830)
    perm=list(range(320));r.shuffle(perm)
    flip=set(perm[:160])
    all_ids=list(range(2436));r.shuffle(all_ids)
    bank=labels['bank'];assert len(bank)==422
    order=[];pool=[]
    for _ in range(16):
        ps=list(range(320));r.shuffle(ps)
        for b in range(20):
            if len(pool)<8:
                nxt=list(range(422));r.shuffle(nxt);pool+=nxt
            web=[r.choice(bank[pool.pop(0)])for k in range(8)]
            seq=ps[b*16:(b+1)*16]
            plain=[all_ids[(len(order)*16+j)%2436]for j in range(16)]
            order.append(dict(pair=seq,plain=plain,web=web))
    return order,sorted(flip)

def pair_gap(logits,y):
    s=logits.reshape(-1,2,logits.size(-1))
    y=y.reshape(-1,2)
    own=s.gather(-1,y[...,None]).squeeze(-1)
    rival=s.gather(-1,y.flip(1)[...,None]).squeeze(-1)
    return F.softplus(1.5-own+rival).mean()
