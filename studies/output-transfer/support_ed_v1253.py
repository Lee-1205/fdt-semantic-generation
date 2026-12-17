"""Estimate prior support from the second moment of shared fuzzy activities. No example keys."""
import numpy as np
def sparse(z,j):
    p=z['p'][j];w=z['pw'][j].astype('d')
    w/=np.maximum(np.linalg.norm(w,axis=1,keepdims=True),1.e-12)
    return p,w
def covariance(p,w,guard):
    # Training-only aggregate sufficient statistic, with a ridge prior.
    G=np.eye(1024)*.25
    for j in range(0,len(p),1024):
        guard();a=p[j:j+1024];b=w[j:j+1024]
        np.add.at(G,(a[:,:,None],a[:,None,:]),b[:,:,None]*b[:,None,:])
    guard()
    L=np.linalg.solve(G,np.eye(1024))
    assert np.linalg.norm(G@L-np.eye(1024))<1.e-8
    return L
def leverage(p,w,L):
    return np.einsum('ni,nij,nj->n',w,L[p[:,:,None],p[:,None,:]],w,optimize=False)
def values(p,w,L,guard):
    r=[]
    for j in range(0,len(p),1024):
        guard();a=p[j:j+1024];b=w[j:j+1024]
        r.append(leverage(a,b,L))
    return np.concatenate(r)
def novelty(v):
    # Regularized training leverage is strictly below one for any prior included at least once.
    return (v>=1.)|(v<=1.e-12)
