"""Shared positive fuzzy coefficients. Keep the budget at 24 addresses and
choose each additional direction for what is still unexplained."""
import numpy as np
from components_ed_v1096 import unit

def residual(vec,D,guard):
    assert D.shape==(1024,192) and vec.shape[1]==192
    gram=D@D.T
    ids=np.empty((len(vec),24),'i');mass=np.empty(ids.shape,'f')
    for j in range(0,len(vec),256):
        guard()
        sub=slice(j,j+256);score=vec[sub]@D.T
        prev=np.zeros_like(score,dtype=bool);rows=np.arange(len(score))
        for t in range(24):
            score[prev]=-np.inf
            c=score.argmax(1);weight=np.maximum(score[rows,c],0.)
            prev[rows,c]=True
            score-=weight[:,None]*gram[c]
            ids[sub,t]=c;mass[sub,t]=weight
    assert np.isfinite(mass).all() and (mass>=0).all()
    return ids.astype('i2'),unit(mass).astype('f2')

def project(ids,mass,D,guard):
    out=np.empty((len(ids),D.shape[1]),'f')
    for i in range(0,len(ids),512):
        guard()
        s=slice(i,i+512)
        out[s]=unit(np.einsum('ij,ijk->ik',mass[s].astype('f'),D[ids[s]]))
    return out
