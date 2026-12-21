"""Local fuzzy evidence from the marked word and its neighbors.
All arguments are packet fields or global numeric weights. No string lookup."""
import numpy as np
from components_ed_v1096 import unit

def key(p,w):
    q=np.column_stack([p.astype('i2'),w.astype('f2').view('i2')]).astype('i2')
    return q.view('V96').ravel()

def addresses(z,bank,tick):
    a=key(bank['p'],bank['pw'])
    b=key(z['p'],z['pw'])
    order=np.argsort(a);assert len(np.unique(a))==len(a)
    k=order[np.minimum(np.searchsorted(a[order],b),len(order)-1)]
    k[a[k]!=b]=-1
    tick()
    return k

def features(z,o,sites,B,tick):
    assert o[-1]==len(z['mark']) and o[0]==0
    assert np.array_equal(sites,np.unique(sites))
    sent=np.searchsorted(o,sites,side='right')-1
    left=o[sent];right=o[sent+1]
    C=unit(B[:,96:]);eye=np.eye(10,dtype='f')
    kp=key(z['p'],z['pw'])
    def proj(k,t):
        return unit(np.einsum('ni,nij->nj',z[k+'w'][t].astype('f'),C[z[k][t]]))
    prior=np.zeros((len(kp),96),'f')
    for j in range(0,len(kp),4096):
        tick()
        s=slice(j,j+4096);prior[s]=proj('p',s)
    feats=[]
    for j in range(0,len(sites),1024):
        tick()
        s=slice(j,j+1024);p=sites[s]
        cue=proj('c',p)
        form=[eye[z['mark'][p]]]
        side=[]
        for sign in (-1,1):
            h=np.zeros_like(cue)
            for dist in range(1,7):
                l=p+dist*sign
                inside=(l>=left[s])&(l<right[s]);l=np.where(inside,l,p)
                g=z['mark'][l]
                if dist<=3:form.append(eye[np.where(inside,g,9)])
                gain=np.where((g==7)|(g==8),1.,np.where(g>0,.38,.55))
                valid=inside&(kp[l]!=kp[p])
                h+=prior[l]*(gain*valid/(dist**.65))[:,None]
            side.append(unit(h))
        feats.append(np.column_stack([cue,*side,unit(np.column_stack(form))]))
    X=np.vstack(feats)
    assert np.isfinite(X).all()and X.shape==(len(sites),358)
    return X
