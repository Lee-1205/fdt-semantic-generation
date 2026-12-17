"""Numerical carrier. No source words, position, length, spelling or candidate id in the decoded packet."""
import numpy as np
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-6)
def carrier(g,fit,guard):
    # Equality audit happens BEFORE the projection.
    n=70184;ptr=g['offset'];col=g['group'];mass=g['mass']
    assert len(ptr)==n+1 and len(col)==len(mass)
    rng=np.random.default_rng(1008)
    bases=unit(rng.normal(size=(8023,192)).astype('f'))
    grp=np.zeros((n,192),'f')
    own=np.repeat(np.arange(n),np.diff(ptr))
    for i in range(0,len(own),16384):
        guard();p=slice(i,i+16384)
        np.add.at(grp,own[p],bases[col[p]]*np.sqrt(mass[p,None]))
    usage=unit(fit)
    return unit(grp),usage
def xfer(graph,usage,h,ptr,v,guard):
    # Soft distribution. Never truncate at top-1 or select by reference ID.
    a=np.zeros((len(ptr)-1,graph.shape[1]+usage.shape[1]),'f')
    j=np.repeat(np.arange(len(a)),np.diff(ptr))
    for i in range(0,len(j),8192):
        guard();p=slice(i,i+8192)
        np.add.at(a,j[p],np.column_stack([graph[h[p]],usage[h[p]]])*v[p,None])
    return a
