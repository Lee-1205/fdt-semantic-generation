"""Pairwise ridge on nonidentical labels within identical Kp and predicted morphology.
Compute all unordered cross-target differences without sampling and without a pair matrix.
"""
import numpy as np
def grouped(x,y,g):
    # L = sum over groups (n*I-11') minus the same within (g,y).
    k=np.unique(np.column_stack([g,y]),axis=0,return_inverse=True)[1].reshape(-1)
    def lap(v):
        n=np.bincount(v)
        sums=np.zeros((len(n),x.shape[1]),'d')
        np.add.at(sums,v,x)
        return n[v,None]*x-sums[v]
    size=np.bincount(g)[g]-np.bincount(k)[k]
    N=int(size.sum())//2
    assert N>0
    return lap(g)-lap(k),N,int(np.sum(size>0))

def fitpair(x,y,g,alpha,guard):
    n=len(x);d=x.shape[1];m=int(y.max())+1
    assert n==len(g)==len(y)
    x=x.astype('d');mu=x.mean(0);x-=mu
    lhs=x.T@x;lhs.flat[::d+1]+=3.
    guard()
    w=x
    if alpha:
        z,nedge,active=grouped(x[:,201:],y,g)
        # For any pair P and G are identical, so no prior term can reduce this loss.
        assert nedge==400089 and active==32728
        scale=alpha*n/(2*nedge)
        lhs[201:,201:]+=scale*(x[:,201:].T@z)
        w=x.copy();w[:,201:]+=scale*z
        assert np.max(np.abs(z.sum(0)))<1.e-6
        del z
    rhs=np.zeros((m,d),'d');np.add.at(rhs,y,w)
    guard()
    W=np.linalg.solve(lhs,rhs.T)
    err=np.linalg.norm(lhs@W-rhs.T)/np.linalg.norm(rhs)
    assert err<1e-8 and np.isfinite(W).all()
    b=np.bincount(y,minlength=m)/n-mu@W
    return W.astype('f'),b.astype('f'),float(err)
