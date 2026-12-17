"""Limit context-invariant corrections when coverage is missing.
The base reader still receives the complete fuzzy prior and both contextual channels."""
from contrast_ed_v1245 import row_features
from product_ed_v1232 import features
import numpy as np
def shrink(X,B,w,W,b,R,K,guard):
    S=features(X,B,'true',w)@W+b
    H=np.zeros_like(S);C=np.zeros_like(S)
    total=np.zeros_like(S)
    for j,q in enumerate(row_features(X,R['D'],R['G'],R['fr'],S)):
        guard()
        z=q*K['novel'][j]
        total+=z
        if j in (0,1,6,7,8):C+=z
        else:H+=z
    assert np.allclose(total,C+H,atol=3.e-6)
    return dict(original=total,quarter=C+.25*H,zero=C,base=S)
