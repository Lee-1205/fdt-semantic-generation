"""Shared nonnegative fuzzy components. No task fields or sense dictionary."""
import numpy as np
def unit(x):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=1,keepdims=True))

def membership(x,D,k):
    # Nonnegative matching pursuit. One column cannot be selected twice.
    n=len(x);rows=np.arange(n)
    u=x.copy()
    idx=np.empty((n,k),'i');w=np.zeros((n,k),'f')
    for j in range(k):
        b=u@D.T
        if j:b[rows[:,None],idx[:,:j]]=-2.
        col=b.argmax(1);idx[:,j]=col
        v=np.maximum(b[rows,col]-.075,0.)
        w[:,j]=v;u-=v[:,None]*D[col]
    return idx,w,float((u**2).sum())

def sparse(x,D,guard,k=6):
    out=np.zeros((len(x),len(D)),'f');err=0.
    for i in range(0,len(x),1024):
        guard()
        ix,w,e=membership(x[i:i+1024],D,k)
        out[i+np.arange(len(w))[:,None],ix]=w
        err+=e
    return out,err/len(x)

def dictionary(q,guard):
    x=q['decoder']
    x=unit(x-x.mean(0))
    rng=np.random.default_rng(1092)
    D=unit(rng.standard_normal((1024,x.shape[1]),dtype='f'))
    history=[]
    for i in range(9):
        guard()
        z,err=sparse(x,D,guard)
        mass=z.sum(0)
        history.append([float(err),int((mass>0).sum()),float((z>0).sum(1).mean())])
        if i==8:break
        # Simultaneous residual dictionary step and projection onto the unit sphere.
        speed=(z*z).sum(0)
        delta=z.T@(x-z@D)
        D=unit(D+.55*delta/(speed[:,None]+1.))
    assert np.isfinite(D).all() and history[-1][0]<history[0][0]
    # Square root of fuzzy membership, independent of past annotations.
    kp=np.sqrt(z/np.maximum(z.sum(1,keepdims=True),1.e-8))
    return dict(D=D,lex=x,kp=kp,history=np.asarray(history))
