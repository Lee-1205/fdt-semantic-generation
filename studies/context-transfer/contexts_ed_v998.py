"""Train and emit numerical K_P/K_C semantic votes. No gold or English answer at inference."""
import numpy as np
from grammar_ed_v966 import posterior
H=70184
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-6)
def lexicon(bank,count):
    # Frozen contextual-prediction output columns as a distributional basis.
    v=bank['decoder'].copy()
    v-=v.mean(0)
    lex=np.zeros((len(count),v.shape[1]),'f')
    lex[bank['word']]=unit(v)
    w=np.log((1.+count.sum())/(2+count)).astype('f')
    w=np.minimum(np.maximum(w-4.,0.),6.)**1.35
    return lex,w
def local(x,o,sites,vec,w,guard):
    sent=np.searchsorted(o[1:],sites,side='right')
    y=np.zeros((len(sites),vec.shape[1]),'f')
    for d in [-5,-4,-3,-2,-1,1,2,3,4,5]:
        guard()
        mid=sites+d
        keep=np.flatnonzero((mid>=o[sent])&(mid<o[sent+1]))
        keep=keep[x[mid[keep]]!=x[sites[keep]]]
        for j in range(0,len(keep),16000):
            b=keep[j:j+16000];a=x[mid[b]]
            y[b]+=vec[a]*(w[a,None]/abs(d)**.25)
    return unit(y)
def bank(ctx,h):
    # sum contexts for each sense, including all singletons
    v=np.zeros((H,ctx.shape[1]),'f')
    for i in range(0,len(h),16384):
        np.add.at(v,h[i:i+16384],ctx[i:i+16384])
    return v
def vote(ctx,ptr,h,prior,value,count,guard):
    site=np.repeat(np.arange(len(ctx)),np.diff(ptr))
    assert site.size==h.size==prior.size
    c=unit(value)*np.sqrt(count[:,None]/(count[:,None]+2)).astype('f')
    z=np.empty(len(h),'f')
    for i in range(0,len(site),16384):
        guard()
        k=slice(i,i+16384)
        z[k]=(ctx[site[k]]*c[h[k]]).sum(1)
    return posterior(site,np.log(np.maximum(prior,1.e-27))+9*z,len(ctx))
