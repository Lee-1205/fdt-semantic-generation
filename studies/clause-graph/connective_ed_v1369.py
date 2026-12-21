"""Train a connective detector from labeled training dependencies.
Runtime inputs are normalized fuzzy readings, estimated tags and boundaries.
No lexical string or annotation is supplied to the numerical detector."""
import numpy as np
from components_ed_v1096 import unit
def design(P,C,t,o,B,tags):
    # Reading a prior prototype is insufficient: the same one can be a preposition.
    ix=np.flatnonzero((P@B.T).max(1)>.995)
    G=np.eye(49,dtype='f')[t];s=np.repeat(np.arange(len(o)-1),np.diff(o))[ix]
    blocks=[np.ones((len(ix),1),'f'),P[ix]@B.T,C[ix],G[ix]]
    V=np.isin(t,[tags.index(x)for x in ('VBD','VBZ','VBP','MD')])
    N=np.isin(t,[tags.index(x)for x in ('NNP','NN','NNS','NNPS','PRP','WP')])
    for side in [-1,1]:
        seen=np.zeros(len(ix),bool)
        near=[]
        for j in range(1,9):
            k=ix+side*j
            ok=(k>=o[s])&(k<o[s+1])
            p=np.where(ok,k,ix)
            if j<=3:blocks.append(G[p]*ok[:,None])
            near.extend((ok&V[p],ok&N[p],ok&V[p]&seen,~ok))
            seen|=ok&N[p]
        blocks.append(np.stack(near,1).astype('f'))
    return ix,np.column_stack(blocks)
def logistic(X,y,guard):
    A=X.astype('d');y=y.astype('d');w=np.zeros(A.shape[1],'d')
    reg=np.full(len(w),2.);reg[0]=.1;history=[]
    for _ in range(10):
        guard()
        v=A@w;p=1/(1+np.exp(-v));g=A.T@(p-y)+reg*w
        H=A.T@((p*(1-p))[:,None]*A)+np.diag(reg)
        history.append(float((np.logaddexp(0,v)-y*v).sum()+.5*(reg*w)@w))
        w-=np.linalg.solve(H,g)
    assert np.isfinite(w).all() and history[-1]<history[0]
    return w.astype('f'),history
def route(t,B,fit,tags,guard):
    from event_ed_v1115 import states
    U=states(t,B,guard)
    j,F=design(U['P'],U['C'],t['g'],t['o'],fit['basis'],tags)
    return j,F@fit['coef'],U['P'][j]
