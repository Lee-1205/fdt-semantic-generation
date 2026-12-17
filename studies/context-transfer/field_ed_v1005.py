"""Train optional domain evidence from document word frequencies, with no manual document-to-sense binding."""
import numpy as np
from grammar_ed_v966 import posterior
def basis(c,global_count,mode):
    c=c.astype('f').copy();c[:2]=0
    tot=c.sum(0)
    r=c if mode=='size' else c/tot*tot.mean()
    loc=(r+1)/(r.sum(1,keepdims=True)+r.shape[1])
    strength=np.maximum(0.,np.log(loc*len(tot)))**2
    strength*=np.minimum(1,c.sum(1,keepdims=True)/4)
    strength*=np.clip(np.log((1+global_count.sum())/(global_count[:,None]+1))-4,0,6)/6
    if mode=='no_rare':strength[global_count<10]=0
    return strength.astype('f')
def read(x,o,sites,emb,guard):
    p=np.searchsorted(o[1:],sites,side='right')
    y=np.zeros((len(sites),emb.shape[1]),'f')
    for j in range(-10,11):
        if not j:continue
        guard()
        at=sites+j
        legal=np.flatnonzero((at>=o[p])&(at<o[p+1]))
        use=legal[x[at[legal]]!=x[sites[legal]]]
        y[use]+=emb[x[at[use]]]/abs(j)**.18
    return y/np.maximum(1.,y.sum(1,keepdims=True))
def fit(u,o,at,y,emb,guard):
    z=read(u,o,at,emb,guard)
    key=np.zeros((70184,z.shape[1]),'f')
    np.add.at(key,y,z)
    # Strength depends on empirical support across teaching sentences.
    return key/np.maximum(2.,key.sum(1,keepdims=True))
def combine(x,o,ptr,h,base,emb,key,guard):
    ctx=read(x,o,np.arange(len(x)),emb,guard)
    site=np.repeat(np.arange(len(x)),np.diff(ptr))
    evidence=(ctx[site]*key[h]).sum(1)
    return posterior(site,np.log(np.maximum(base,1.e-27))+6*evidence,len(x))
