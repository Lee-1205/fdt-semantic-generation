"""Shared contrast metric. The only model inputs are numerical readings, not the triplets."""
import numpy as np
def unit(X):
    return X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-7)
def blocks(X):
    assert X.shape[1]==594
    # C, P*C, signed associative neighbour, P*signed, neighbouring grammar
    return [X[:,201:297],X[:,297:393],X[:,393:489],X[:,489:585],X[:,585:]]
def code(X):
    return np.column_stack(blocks(X))
def learn(F,T,w,guard):
    # Whiten differences within spellings. Select positive directions of
    # contrast in the regularized within-spelling metric.
    n=F.shape[1]
    cov=[]
    for col in (1,2):
        S=np.zeros((n,n),'d')
        for j in range(0,len(T),2048):
            guard()
            a=T[j:j+2048]
            d=(F[a[:,0]]-F[a[:,col]]).astype('d')*np.sqrt(w[j:j+len(a),None])
            S+=d.T@d
        cov.append(S/w.sum())
    pos,neg=cov
    total=(pos+neg)/2
    ridge=np.trace(total)/n*.5
    q,U=np.linalg.eigh(total)
    L=U/np.sqrt(np.maximum(q,0)+ridge)
    lam,V=np.linalg.eigh(L.T@(neg-pos)@L)
    ix=np.argsort(-lam)[:64]
    assert (lam[ix]>0).all()
    R=(L@V[:,ix])*np.sqrt(lam[ix])
    err=float(np.max(np.abs(R.T@(total+ridge*np.eye(n))@R-np.diag(lam[ix]))))
    assert err<1.e-8
    return R.astype('f'),dict(ridge=ridge,error=err,top=float(lam[-1]),last=float(lam[ix[-1]]))
def transform(X,model,name):
    M=code(X)
    return unit((M-model['mu'])@model[name])
