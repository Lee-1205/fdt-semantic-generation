"""Fixed role packet readout. No input text, positions or dev labels enter the word/order decoder."""
import re
import torch
from torch.nn import functional as F
from collections import Counter,defaultdict
from web_ed_v600 import lexicon
from text_ed_v598 import split,norm

def eligible(w):
    return bool(re.fullmatch(r"[a-pr-y]{1,16}|n't|'(?:m|re|d|ll|ve|s)",norm(w)))

def packet(inputs,ix,ptr,aux):
    indices=ptr.argmax(1)
    rows=inputs.rows[ix]
    batch=torch.arange(len(rows))[:,None]
    j=(indices-1).clamp_min(0)
    which=rows[batch,j]
    kp=inputs.codes[which,:32]
    kc=inputs.values[ix][batch,j]
    # A collapsed spelling or number cannot safely identify a concept.
    active=indices.ne(0)
    keep=inputs.safe[which]&active
    return torch.cat([kp,kc],-1)*keep[:,:,None],active,aux[:,2]>0

def rep(x):
    # Cosine readout using shared lexical prior and sentence context.
    a,b=x.chunk(2,-1)
    return torch.cat([F.normalize(a,dim=-1)*.98**.5,F.normalize(b,dim=-1)*.02**.5],-1)

class Projection:
    def __init__(self,train,net,prior,charge):
        self.words=sorted({norm(t)for z in train for t in split(z['x']) if eligible(t)})
        self.weight=rep(lexicon(self.words,net,prior,charge)[0])
        self.seq=defaultdict(Counter)
        for z in train:
            y=z['y'];present=tuple(i for i,t in enumerate(y)if t)
            order=tuple(sorted(present,key=lambda i:y[i]))
            self.seq[present,None][order]+=1
            self.seq[present,bool(z['bits'][2])][order]+=1
    def read(self,h,active,q):
        score=(rep(h.flatten(0,1))@self.weight.T).reshape(*active.shape,-1)
        val,idx=score.topk(2,-1)
        idx=torch.where((val[:,:,0]>.975)&(val[:,:,0]-val[:,:,1]>1e-5),idx[:,:,0],-1)
        idx=torch.where(active,idx,-2)
        out=[]
        for row,ask in zip(idx.tolist(),q.tolist()):
            present=tuple(i for i,v in enumerate(row)if v!=-2)
            counts=self.seq.get((present,ask))or self.seq.get((present,None))
            order=counts.most_common(1)[0][0]if counts else ()
            ys=[self.words[k]if k>=0 else ('?'if k==-1 else '')for k in row]
            phrase=' '.join(ys[i]for i in order)
            out.append(dict(slots=ys,order=list(order),phrase=phrase,question=ask))
        return out,[idx,val]
