"""Four-document contrast. Numeric fuzzy reads only at inference."""
import numpy as np
from read_ed_v1102 import unit

def surround(z,o,u,B,guard):
    # Reconstruct only the first half of neighbors' shared fuzzy prior.
    # No addresses unique to the lexicon and no target-specific features.
    p=z['p'];w=z['pw'];D=unit(B[:,:96])
    assert p.shape==w.shape==(o[-1],24)
    out=np.zeros((len(u),192),'f')
    for i in range(0,len(u),1024):
        guard()
        t=u[i:i+1024];s=np.searchsorted(o,t,'right')-1
        for h,side in enumerate((-1,1)):
            mat=out[i:i+len(t),h*96:(h+1)*96]
            for k in range(1,6):
                v=t+side*k
                a=np.flatnonzero((v>=o[s])&(v<o[s+1]))
                j=v[a]
                take=(p[t[a]]!=p[j]).any(1)|(w[t[a]]!=w[j]).any(1)
                j=j[take]
                mat[a[take]]+=unit(np.einsum('nk,nkd->nd',w[j].astype('f'),D[p[j]]))/(k**.45)
            mat[:]=unit(mat)
    return out

def fit(X,t,w,guard):
    n=X.shape[1]
    mat=np.zeros((3,n,n),'d')
    for j in range(0,len(t),1024):
        guard()
        a,b,c,d=X[t[j:j+1024].T].astype('d')
        scale=.5*np.sqrt(w[j:j+len(a),None]/w.sum())
        for h,y in enumerate((a+b-c-d,a-b+c-d,a-b-c+d)):
            y*=scale;mat[h]+=y.T@y
    total=mat.mean(0)
    diff=mat[0]-.5*(mat[1]+mat[2])
    lam=.5*np.trace(total)/n
    eig,A=np.linalg.eigh(total)
    L=A/np.sqrt(np.maximum(eig,0)+lam)
    q,S=np.linalg.eigh(L.T@diff@L)
    assert q[-64]>0
    U=(L@S[:,-64:])*np.sqrt(q[-64:])
    eps=np.max(abs(U.T@(total+lam*np.eye(n))@U-np.diag(q[-64:])))
    assert eps<1e-8 and np.isfinite(U).all()
    return U.astype('f'),dict(ridge=float(lam),err=float(eps),top=float(q[-1]),last=float(q[-64]))

def project(x,r,model):
    F=np.column_stack((x[:,201:594],r))
    result={}
    for name in ('near','null','sides','wrong'):
        W=model[name]
        result[name]=unit((F[:,:len(W)]-model['center'][:len(W)])@W)
    return result
