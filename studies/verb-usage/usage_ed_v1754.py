"""Cluster local evidence within a base predicate. The geometry is learned on training contexts only."""
import numpy as np
from components_ed_v1096 import unit
def parts(X):
    return [X[:,a:b]for a,b in zip([0,96,192,288],[96,192,288,358])]
def view(X,mu,kind):
    cand=[unit(t) for t in parts(X-mu)]
    weights=dict(context=[1,0,0,0],flanks=[0,1,1,0],mark=[0,0,0,1],
        joint=[1,1,1,.70],no_c=[0,1,1,.70],sum_only=[0,1,1,0])
    if kind=='sum_only':
        both=unit(cand[1]+cand[2]);cand[1]=cand[2]=both
    return unit(np.column_stack([x*w for w,x in zip(weights[kind],cand)]))
def slices(g):
    i=np.argsort(g,kind='stable')
    return np.split(i,np.cumsum(np.bincount(g))[:-1])
def induce(X,g,seed,tick):
    rng=np.random.default_rng(seed)
    centers=[];selected=np.empty(len(X),'i');offset=[0]
    for j,ix in enumerate(slices(g)):
        if j%32==0:tick()
        y=X[ix]
        k=max(1,min(48,int(np.sqrt(len(ix)))))
        # Label-free farthest-first initialization on one normalized space.
        c=[int(rng.integers(len(y)))]
        dist=np.full(len(y),-2.,'f')
        for _ in range(1,k):
            dist=np.maximum(dist,y@y[c[-1]])
            dist[c]=2.
            c.append(int(dist.argmin()))
        M=y[c].copy()
        for _ in range(8):
            score=y@M.T
            win=score.argmax(1)
            U=np.zeros_like(M);np.add.at(U,win,y)
            M=unit(U[(U!=0).any(1)])
            if not len(M):M=np.zeros((1,y.shape[1]),'f')
        # Do not export unused centers.
        win=(y@M.T).argmax(1)
        taken,back=np.unique(win,return_inverse=True)
        selected[ix]=back.ravel()+offset[-1]
        centers.append(M[taken]);offset.append(offset[-1]+len(taken))
    return np.vstack(centers),np.array(offset),selected
