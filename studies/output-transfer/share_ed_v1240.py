"""Common output geometry learned from the prior using a frozen code table."""
import numpy as np
from metric_ed_v1231 import unit
def build(weights,bank):
    i=np.argpartition(-weights,23,axis=1)[:,:24]
    i.sort(axis=1)
    v=np.take_along_axis(weights,i,axis=1).astype('f2').astype('f')
    return unit(np.einsum('nk,nkd->nd',v,bank[i],optimize=False))
def geometry(U,ok):
    # ZCA whitening across the output vocabulary to suppress broad frequency directions.
    V=U[ok].astype('d')
    V-=V.mean(0)
    A=V.T@V
    s,L=np.linalg.eigh(A)
    r=.25*np.trace(A)/len(A)
    V=unit(((V@L)/np.sqrt(s+r))@L.T)
    out=np.zeros_like(U);out[ok]=V
    return out
def project(W,U):
    # Ridge fit on U_y is W @ U, by linearity of the fixed ridge operator.
    # Keep the original bias and remove the diagonal to isolate cross-label effects.
    M=W@U
    self_term=W*(U*U).sum(1)
    return (M@U.T-self_term).astype('f')
def arms(W,b,U,sign):
    off=project(W,U)
    ctrl=project(W,U*sign[:,None])
    # Match the RMS of the arm-specific increment on the coefficient matrix.
    def add(Q):return W+Q*(.5*np.linalg.norm(W)/np.linalg.norm(Q))
    return dict(base=W,shared=add(off),flip=add(ctrl))
