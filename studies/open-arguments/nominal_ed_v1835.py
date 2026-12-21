"""Fuzzy context of a missing head. No centre spelling, shape, case, POS or length."""
import numpy as np
def features(z,ix,no_p=False,no_c=False,no_g=False):
    o=z['o']; s=np.searchsorted(o,ix,side='right')-1
    assert (s>=0).all() and (s<len(o)-1).all()
    blocks=[np.ones((len(s),1),'f')]
    for d in (-1,1,-2,2):
        valid=(ix+d>=o[s])&(ix+d<o[s+1])
        near=np.where(valid,ix+d,ix)
        blocks.append((~valid).astype('f')[:,None])
        pos=np.eye(49,dtype='f')[z['g'][near]]
        blocks.append(pos*(valid[:,None]&bool(not no_g)))
        blocks.append(z['P'][near].astype('f')*(valid[:,None]&bool(not no_p)))
    blocks.append(z['C'][ix].astype('f')*float(not no_c))
    return np.column_stack(blocks)
def predict(z,ix,W,**ablate):
    return features(z,ix,**ablate)@W
