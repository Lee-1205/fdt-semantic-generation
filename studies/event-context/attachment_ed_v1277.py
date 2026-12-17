"""Does a modifier qualify the predicate or its object? Only fuzzy lexical vectors enter."""
import numpy as np
def design(P):
    from components_ed_v1096 import unit
    assert P.shape[1:]==(4,192)
    v,n,p,h=P.transpose(1,0,2)
    return dict(single=np.column_stack((np.ones(len(p)),2*p)),
                joint=np.column_stack((np.ones(len(p)),2*p,v,n,h,unit((v-n)*p),unit(p*h),unit((v-n)*h))))
def fit(X,y):
    G=X@X.T
    G.flat[::len(G)+1]+=3
    u=np.linalg.solve(G,y)
    assert np.linalg.norm(G@u-y)<1.e-7
    return X.T@u
