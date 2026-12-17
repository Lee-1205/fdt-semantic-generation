"""Read only anonymous components and predicted morphology. No token or lexical ID."""
import numpy as np
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-7)
def embed(z,u,v,B,omit=False):
    # Read 24 addresses per channel. B is one global component matrix only.
    def mix(key,index,bank):
        a=z[key][index];w=z[key+'w'][index].astype('f')
        if omit:
            w[np.arange(len(a)),w.argmax(1)]=0
        return unit(np.einsum('nk,nkd->nd',w,bank[a],optimize=False))
    p=mix('p',u,B)
    c=mix('c',v,unit(B[:,96:]))
    g=np.eye(9,dtype='f')[z['mark'][u]]
    return g,p,c
def inputs(g,p,c):
    # A shared basis, not a per-word dictionary, maps both reads into one coordinate system.
    return np.column_stack([g,p,c,unit(p[:,96:]*c)])
def fit(X,y,n,lam):
    # Multiresponse ridge, no intercept penalty (centering). No dense n-by-label matrix.
    X=X.astype('d');mu=X.mean(0);X-=mu
    lhs=X.T@X
    lhs.flat[::len(lhs)+1]+=lam
    rhs=np.zeros((n,X.shape[1]),'d')
    np.add.at(rhs,y,X)
    w=np.linalg.solve(lhs,rhs.T)
    err=float(np.linalg.norm(lhs@w-rhs.T)/np.linalg.norm(rhs))
    assert err<1e-8 and np.isfinite(w).all()
    b=np.bincount(y,minlength=n)/len(y)-mu@w
    return w.astype('f'),b.astype('f'),err
