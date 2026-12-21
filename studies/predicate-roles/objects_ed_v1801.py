"""Fuzzy noun evidence near a predicate. No evaluation annotation or text."""
from components_ed_v1096 import unit
import numpy as np

def init(load):
    v=load(1528,'vectors');n=len(v['membership'])
    H=np.zeros((n,1024),'f')
    H[np.arange(n)[:,None],v['membership']]=v['weight']
    q=dict(load(1800,'trained'));pairs=load(1791,'observed')['pairs']
    order={tuple(p):i for i,p in enumerate(pairs)}
    known=load(1758,'scoring')
    ids=np.array([order[p]for p in zip(known['f'],known['h'])])
    pos=np.searchsorted(q['ids'],pairs[ids,1])
    assert np.all(q['ids'][pos]==pairs[ids,1])
    return unit(unit(H)-q['mu']),q['prior'][pos].astype('f'),q['split'][ids].astype('f')

def features(bank,window,tick,shuffled=False):
    W,C,D=bank
    if shuffled:
        # Deliberate mismatch of context assignments within each root is done outside this routine.
        raise ValueError()
    out=[];available=[]
    for j in [6,0]:
        d=window['idx'][:,j:j+6];gain=window['wt'][:,j:j+6]*np.arange(1,7)**.65
        noun=(gain>.9)&(d>=0);verb=(gain>.30)&(gain<.45)
        at=noun.argmax(1)
        use=noun.any(1)&~(verb&(np.arange(6)<at[:,None])).any(1)
        ids=np.where(use,d[np.arange(len(d)),at],-1)
        available.append(ids)
    return np.column_stack(available)
def columns(bank,indices,entry,row,tick):
    W,C,D=bank
    buf=np.zeros((len(row),4),'f')
    for j in range(2):
        ids=indices[row,j]
        for l in range(0,len(ids),2048):
            if l%65536==0:tick()
            ix=np.flatnonzero(ids[l:l+2048]>=0)+l
            for z,d in enumerate([C,D]):
                buf[ix,2*j+z]=np.einsum('ij,ij->i',W[ids[ix]],d[entry[ix]])
    assert np.isfinite(buf).all()
    return buf
