"""Shared comparison of two fuzzy readings. All feature names are numeric; no input strings."""
import numpy as np
from metric_ed_v1231 import unit
from share_ed_v1240 import build
def table(soft,bank):
    return build(soft,bank)
def columns(X,D):
    p=X[:,9:201];c=X[:,201:297];a,b=p[:,:96],p[:,96:]
    v,w=D[:,:96],D[:,96:]
    exact=(p@D.T)>.99999
    have=(np.linalg.norm(D,axis=1)>.5)[None,:]
    mask=have&~exact
    for src,out in ((a,v),(b,w),(c,w),(X[:,297:393],w),(X[:,393:489],w)):
        yield (unit(src)@unit(out).T)*mask
def moments(X,d,g):
    # Training only. Smooth the grammar association against its global marginal.
    cnt=g.sum(0)
    return np.log((g+np.maximum(g.sum(1,keepdims=True)/g.sum(),1.e-6)*16)/(cnt+16.)/
          np.maximum(g.sum(1,keepdims=True)/g.sum(),1.e-6)).astype('f')
def matrix(X,D,G,fre):
    yield np.broadcast_to(fre,(len(X),len(fre)))
    yield G[X[:,:9].argmax(1)]
    yield from columns(X,D)
def residual(X,D,G,fre,coef):
    out=np.zeros((len(X),len(fre)),'f')
    for c,u in zip(coef,matrix(X,D,G,fre),strict=True):out+=c*u
    return out
def controls(D,counts):
    # Rotate among nearest-frequency partners (pairs, final triple), keep the uncovered rows.
    ix=np.flatnonzero(np.linalg.norm(D,axis=1)>.5)
    seq=ix[np.argsort(counts[ix],kind='stable')]
    assert len(seq)%2==0
    alt=np.arange(len(D))
    alt[seq]=seq.reshape(-1,2)[:,::-1].ravel()
    return alt
