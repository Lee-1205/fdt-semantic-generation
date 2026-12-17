"""Content-first English realization. A missing content channel forces abstention.
Competing outputs are whole-word weights and the shared edit decoder. Never see gold."""
import numpy as np
from spelling_ed_v1120 import spelling
def project(X,U,H,rules,guard):
    x=X.reshape(-1,337)
    p=x[:,:192];g=x[:,192:241]
    ready=np.linalg.norm(p,axis=1)>1.e-6
    assert np.allclose(np.linalg.norm(p[ready],axis=1),1,atol=1e-4)
    tags=g.argmax(1)
    w=U['D'][:,:241];a=w[:,:192]
    norm=np.linalg.norm(a,axis=1)
    eligible=norm>1.e-6
    assert len(w)==18042
    # Same scoring function as V1123 with a structural exclusion for empty content.
    idx=[];lemma=[];unconstrained=[]
    for i in range(0,len(p),256):
        guard()
        sl=slice(i,i+256)
        logits=x[sl,:241]@w.T
        unconstrained.append(logits.argmax(1))
        logits[:,~eligible]=-np.inf
        idx.append(logits.argmax(1));lemma.append((p[sl]@H['W'].T).argmax(1))
    idx=np.concatenate(idx);lemma=np.concatenate(lemma);previous=np.concatenate(unconstrained)
    align=(p*a[idx]).sum(1)/norm[idx]
    match=w[idx,192:241].argmax(1)==tags
    sim=(p*H['W'][lemma]).sum(1)
    spell=[spelling(rules[0][u],int(t),rules[1])if r else ''for r,u,t in zip(ready,lemma,tags)]
    # Require much stronger evidence than merely beating the current word.
    use=ready&((~match)|(align<.99))&(sim>=.99)
    keep=ready&(match&(align>=.99)|use)
    shape=X.shape[:-1]
    return {k:np.asarray(v).reshape(shape)for k,v in dict(ready=ready,use=use,keep=keep,
        previous=U['y'][previous],choice=U['y'][idx],spell=spell,align=align,sim=sim,match=match).items()}
