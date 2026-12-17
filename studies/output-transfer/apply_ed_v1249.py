"""No gold mask at inference. Evaluate every output, including competitors outside the training shortlist."""
import numpy as np
from contrast_ed_v1245 import row_features
from product_ed_v1232 import features
def logits(X,B,w,W,b,R,K,guard):
    guard()
    raw=features(X,B,'true',w)@W+b
    D,G,fr,perm=[R[k]for k in ('D','G','fr','perm')]
    mats={name:np.zeros_like(raw)for name in K}
    prior=np.zeros_like(raw)
    for i,t in enumerate(row_features(X,D,G,fr,raw)):
        guard()
        for k in K:mats[k]+=t*K[k][i]
        if i<4:prior+=t*K['joint'][i]
    mats['unlinked']=prior
    mats['shuffled']=prior+(mats['joint']-prior)[:,perm]
    mats['base']=raw
    return mats
