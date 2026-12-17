"""Frozen, numeric, sentence-local contextual selection between definitions."""
import numpy as np
from contextual_ed_v932 import describe

def unpack(ptr,ix):
    st=ptr[ix];n=ptr[ix+1]-st
    j=np.repeat(np.arange(len(ix)),n)
    return j,np.repeat(st-n.cumsum()+n,n)+np.arange(len(j))

def marginal(owner,wt,n):
    return np.bincount(owner,weights=wt,minlength=n).astype('f')

def posterior(owner,logit,n):
    best=np.full(n,-np.inf,'f')
    np.maximum.at(best,owner,logit)
    raw=np.exp(logit-best[owner])
    return raw/marginal(owner,raw,n)[owner]

def expand(words,prior,g,hit):
    # No access to tags, lemmas, examples, preferred senses, test locations.
    _,_,ctx=describe(words,prior)
    ctx/=np.maximum(np.linalg.norm(ctx,axis=1,keepdims=True),1.e-8)
    own,col=unpack(g['ext'],words)
    key=g['more'][col]
    j,k=unpack(g['offset'],key)
    graph=marginal(j,ctx[own[j],g['group'][k]]*np.sqrt(g['mass'][k]),len(key))
    # Explicit gloss overlap control. Ignore the center spelling everywhere.
    j,k=unpack(g['start'],key)
    term=g['word'][k]
    hit[words]=True
    gloss=marginal(j,(hit[term]&(term!=words[own[j]]))*g['idf'][term],len(key))
    hit[words]=False
    # Recover earlier inventory as an independent control.
    j,k=unpack(g['ptr'],words)
    prev=g['rows'][k]
    where=np.searchsorted(own*70184+key,j*70184+prev)
    assert np.array_equal(prev,key[where]) and np.array_equal(j,own[where])
    old=np.zeros(len(key),'f')
    old[where]=g['seed'][k]
    return np.column_stack((old,graph,gloss))
