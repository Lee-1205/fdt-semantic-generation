"""Audit lexical substitutions without source tokens or lexical form lookups at input."""
import numpy as np
import torch
from torch.nn import functional as F
def score(bank,vectors,charge):
    assert bank.ndim==2 and bank.size(1)==64
    lookup={}
    words=sorted(vectors)
    for i in range(0,len(words),192):
        charge('language')
        group=words[i:i+192]
        vals=torch.from_numpy(np.frombuffer(b''.join(group),dtype=np.float32).copy().reshape(-1,64))
        assert torch.isfinite(vals).all()
        unit=F.normalize(vals[:,:32])
        local=F.normalize(vals[:,32:])
        jp=unit@F.normalize(bank[:,:32]).T
        jc=local@F.normalize(bank[:,32:]).T
        total=.98*jp+.02*jc
        assert torch.isfinite(total).all()
        data=[]
        for log in [jp,total]:
            val,ix=log.topk(2,1)
            data.append(list(zip(ix[:,0].tolist(),val[:,0].tolist(),(val[:,0]-val[:,1]).tolist())))
        for key,(a,sa,ma),(b,sb,mb)in zip(group,*data,strict=True):
            mixture=b if sb>.975 and mb>1e-5 else None
            strong=a if sa>=.99999 and ma>1.e-6 else None
            # Require both paths to independently support the same candidate.
            lookup[key]=(mixture,mixture if strong==mixture else None,sa,ma,sb,mb)
    return lookup
def collect(node,values):
    if node:
        assert type(node[2]) is bytes and len(node[2])==256
        values.add(node[2])
        for c in node[3]:collect(c,values)
def emit(packet,grammar,lookup,vocabulary,arm):
    q,g=packet
    def walk(node):
        r,p,value,kids=node
        k=lookup[value][arm]
        return r,p,vocabulary[k]if k is not None else '?',tuple(sorted(walk(c)for c in kids))
    tree=walk(g)if g else None
    words=grammar.realize((q,tree))if tree else []
    return dict(question=q,words=words,graph=tree,phrase=' '.join(words).replace(" n't","n't").replace(" '","'"))
