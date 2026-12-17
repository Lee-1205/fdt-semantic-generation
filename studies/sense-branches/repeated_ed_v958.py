"""Diagnostic only. Contrastive residual against repeated forms within one sentence.
Tests whether subtracting common preferences over-differentiates same-meaning repeats.
The readout never observes which pair has been authored to repeat the same sense.
"""
import numpy as np
def residual(bank,alpha):
    ptr=bank['ptr'];form=bank['x']
    q=bank['no_prior']
    out=q.copy()
    for l,h in zip(bank['row'],bank['row'][1:]):
        for w in np.unique(form[l:h]):
            sel=np.flatnonzero(form[l:h]==w)+l
            if len(sel)<2 or ptr[sel[0]+1]==ptr[sel[0]]:continue
            dest=ptr[sel,None]+np.arange(ptr[sel[0]+1]-ptr[sel[0]])
            ids=bank['key'][dest]
            assert (ids==ids[0]).all()
            log=np.log(q[dest].clip(1.e-20))
            centered=log-alpha*log.mean(0,keepdims=True)
            raw=np.exp(centered-centered.max(1,keepdims=True))
            out[dest]=raw/raw.sum(1,keepdims=True)
    return out
