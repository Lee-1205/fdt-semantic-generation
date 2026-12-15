"""Predict 14 attached fields from frozen V600 contextual features."""
from web_ed_v600 import Web,Inputs,Usage
from role_ed_v601 import Projection,packet,eligible
import torch
from torch import nn
from torch.nn import functional as F
from collections import Counter

class Frozen(Web):
    def forward(self,x,mask):
        z=self.lift(x)
        for norm,layer in zip(self.pre,self.local):
            z=z+F.gelu(layer((norm(z)*mask[:,:,None]).transpose(1,2)).transpose(1,2))
        z=self.enc(z*mask[:,:,None],src_key_padding_mask=~mask)
        logits=self.query(z).masked_fill(~mask[:,:,None],-1e4)
        h=(logits[:,:,0].softmax(1)[:,None]@z).squeeze(1)
        ptr=torch.cat([self.null(h)[:,None],logits],1)
        return ptr,self.bits(h),self.pos(z),z
class Attach(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift=nn.Sequential(nn.Linear(80+42+110+6,96),nn.LayerNorm(96),nn.GELU())
        self.layers=nn.ModuleList([nn.Conv1d(96,96,3,padding=i,dilation=i)for i in (1,2,4)])
        self.norm=nn.LayerNorm(96)
        self.read=nn.Linear(96,14)
        self.missing=nn.Linear(96,14)
    def forward(self,x,mask,base):
        ptr,bits,tags,z=base
        a,b=tags.split([18,24],-1)
        p=ptr.softmax(1)[:,1:]
        u=self.lift(torch.cat([z,x,a.softmax(2),b.softmax(2),p],2))
        for conv in self.layers:
            v=conv((self.norm(u)*mask[:,:,None]).transpose(1,2)).transpose(1,2)
            u=u+F.dropout(F.gelu(v),.14,self.training)
        u=self.norm(u)
        h=(p[:,:,0,None]*u).sum(1)
        logits=self.read(u).masked_fill(~mask[:,:,None],-1e4)
        return torch.cat([self.missing(h)[:,None],logits],1)
def objective(ext,target):
    raw=F.cross_entropy(ext,target,reduction='none')
    weight=torch.where(target>0,1.,.29)
    return (raw*weight).sum()/weight.sum(),(ext.argmax(1)==target).all(1).sum()

def legal(ptr):
    y=ptr.argmax(1);out=y.clone()
    for i in range(6,20):
        parent=0 if i in (6,7,11)else 7 if i<=10 else 1 if i<16 else 2
        bad=(out[:,parent]==0)|(out[:,:i]==out[:,i,None]).any(1)
        out[bad,i]=0
    return F.one_hot(out,num_classes=ptr.size(1)).transpose(1,2)

class Realizer(Projection):
    """Linearize by TRAIN precedence. No DEV order, text, index, or gold length at readout."""
    def __init__(self,train,net,prior,charge):
        super().__init__(train,net,prior,charge)
        self.pre=Counter()
        for row in train:
            y=row['y'];q=bool(row['bits'][2])
            have=[j for j,n in enumerate(y) if n]
            for i in have:
                for j in have:
                    if y[i]<y[j]:
                        self.pre[q,i,j]+=1;self.pre[None,i,j]+=1
    def emit(self,h,m,q):
        rows,raw=self.read(h,m,q)
        for r in rows:
            ids=[i for i,w in enumerate(r['slots'])if w]
            ask=r['question']
            def before(i,j):
                def score(g):return self.pre[g,i,j],self.pre[g,j,i]
                a,b=score(ask);c,d=score(None)
                return (a+4*(c+1)/(c+d+2))/(a+b+4)
            order=sorted(ids,key=lambda i:sum(before(j,i) for j in ids))
            phrase=' '.join(r['slots'][j]for j in order).replace(" n't","n't").replace(" '","'")
            r.update(order=order,phrase=phrase)
        return rows,raw
