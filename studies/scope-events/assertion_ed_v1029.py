"""Learn whether a distributed token reverses event assertion in a single scope.
Training examples label the entire proposition. Greedy residual reduction over GF(2).
No lexical list, gold spans, token IDs, or reference-class indicators at inference.
"""
import numpy as np
def fit(sentences,negative):
    types={}
    design=[]
    for words in sentences:
        design.append([types.setdefault(w.tobytes(),len(types)) for w in words])
    n=len(design)
    x=np.zeros((n,len(types)),dtype=bool)
    for i,u in enumerate(design):
        for j in u:x[i,j]^=True
    v=np.array([np.frombuffer(k,dtype='f')for k in types])
    # Iteratively fix the most successful signed term. Break ties in favor of high precision.
    error=negative.astype(bool)
    records=[];chosen=[]
    for _ in range(12):
        gain=(error[:,None]^x).sum(0)
        best=int(gain.min())
        if best>=error.sum():break
        c=np.flatnonzero(gain==best)
        col=int(c[x[:,c].sum(0).argmin()])
        records.append([int(error.sum()),col,best,int(x[:,col].sum())])
        chosen.append(col);error^=x[:,col]
    assert not error.any()
    vec=v[chosen]
    sim=v@vec.T
    dist=sim[~np.isin(np.arange(len(v)),chosen)].max()
    return dict(value=vec,mid=np.float32((1+dist)/2),margin=np.float32((1-dist)/2),history=np.array(records),types=v)
def belief(x,t):
    import torch
    sim=(x[:,:,:96]@torch.tensor(t['value']).T).amax(2)
    rev=((sim-float(t['mid']))*14/float(t['margin'])).sigmoid()
    # expectation of the product of independent signed effects
    p=.5-.5*torch.prod(1.-2.*rev,dim=1)
    return torch.stack([1-p,p],1)
