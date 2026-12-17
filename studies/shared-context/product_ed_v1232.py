"""Same parameter count and random map in each channel. No assignment to named concepts."""
import numpy as np
from metric_ed_v1231 import unit,transform
def weights():
    rng=np.random.default_rng(1232)
    return [rng.standard_normal((n,512),dtype='f') for n in (192,64)]
def features(X,model,name,w,rot=None):
    # The random projection is fixed. Each product is a shared bilinear function.
    C=transform(X,model,name)
    if rot is not None:C=C[rot]
    f=unit(X[:,9:201]@w[0])
    h=unit(C@w[1])
    return np.column_stack([X,unit(f*h)])
def ridge(x,y,guard):
    n=x.shape[1];mu=x.mean(0,dtype='d')
    W=np.zeros((1662,n),'d');A=np.eye(n)*3.
    for j in range(0,len(x),1024):
        guard()
        t=x[j:j+1024].astype('d')-mu
        np.add.at(W,y[j:j+1024],t)
        A+=t.T@t
    guard()
    sol=np.linalg.solve(A,W.T);err=np.linalg.norm(A@sol-W.T)/np.linalg.norm(W)
    assert err<1.e-9
    bias=np.bincount(y,minlength=1662)/len(y)-mu@sol
    return sol.astype('f'),bias.astype('f'),float(err)
