"""Frame-free context. Read only normalized fuzzy vectors and grammatical features.
Use separate directions within +/-5, all more distant sites of that sentence and
up to two preceding retained sentences in the same document. No word IDs."""
import numpy as np
from signed_ed_v1107 import neighbours,features
from read_ed_v1102 import unit

def bounds(o,doc):
    assert len(o)==len(doc)+1 and o[0]==0 and np.all(np.diff(o)>0)
    assert np.all(np.diff(doc)>=0) and np.diff(o).max()<=100
    s=np.arange(len(doc));left=s.copy()
    for d in (1,2):
        ok=(s>=d)&(doc==doc[np.maximum(0,s-d)])
        left[ok]=s[ok]-d
    return o[left]

def compress(z,B,guard):
    p=z['p'];w=z['pw']
    # A numeric fingerprint filters only equal Kp. Empty P contributes no mass.
    sig=np.column_stack([p,w.view('i2')]).astype('<i2')
    key=sig.view('V96').ravel()
    T=unit(B[:,96:]);V=np.zeros((len(p),96),'f')
    for j in range(0,len(p),1024):
        guard();r=slice(j,j+1024)
        V[r]=unit(np.einsum('nc,nci->ni',w[r].astype('f'),T[p[r]]))
    return V,key

def extract(z,B,o,doc,sites,guard):
    s=neighbours(z['mark'],o);left=bounds(o,doc)
    V,key=compress(z,B,guard)
    out=np.zeros((len(sites),786),'f')
    for j in range(0,len(sites),512):
        guard()
        sl=slice(j,j+512);u=sites[sl]
        F=features(z,o,s,u,B);target=F[:,105:201]
        # Aggregate sparsely by current site, with a length-independent direction.
        def pool(l,r,local):
            n=r-l;pos=np.repeat(np.arange(len(u)),n)
            v=np.repeat(l-n.cumsum()+n,n)+np.arange(len(pos))
            ok=key[u[pos]]!=key[v]
            if local:ok&=abs(v-u[pos])>5
            pos=pos[ok];v=v[ok]
            mat=np.zeros_like(target)
            if len(pos):
                assert np.all(doc[s[v]]==doc[s[u[pos]]])
                if local:assert np.all(s[v]==s[u[pos]])
                else:assert np.all((s[u[pos]]>s[v])&(s[u[pos]]-s[v]<=2))
                np.add.at(mat,pos,V[v])
            return unit(mat)
        far=pool(o[s[u]],o[s[u]+1],True)
        prev=pool(left[s[u]],o[s[u]],False)
        out[sl]=np.column_stack([F,far,prev])
    return out
def source(X,kind):
    assert X.shape[1]==786
    if kind=='near':return X[:,201:594]
    F=X[:,201:594]
    if kind=='sentence':return np.column_stack((F,X[:,594:690]))
    if kind in ('doc','sign'):return X[:,201:]
    raise ValueError(kind)
def transform(X,params,kind):
    f=source(X,kind)
    return unit((f-params[kind+'_mu'])@params[kind])
def design(X,U,maps):
    from product_ed_v1232 import weights
    a,b=maps
    h=unit(unit(X[:,9:201]@a)*unit(U@b))
    return np.column_stack((X[:,:594],h))
