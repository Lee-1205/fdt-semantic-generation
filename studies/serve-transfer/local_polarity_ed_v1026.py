"""Learn localized polarity evidence over numerical TRAIN vectors. No hand-coded words."""
import numpy as np
def learn(num,negative,guard):
    # Representation shared by many contextual occurrences. Use the normalized lexical part only.
    from collections import Counter
    total=Counter();minus=Counter();values={}
    for i,(sentence,neg)in enumerate(zip(num,negative)):
        if i%256==0:guard()
        types={t.tobytes():t for t in sentence[:,:96]if t.any()}
        values.update(types)
        total.update(types.keys())
        if neg:minus.update(types.keys())
    assert len(num)==len(negative) and np.mean(negative)==.5
    # Beta(1,1) smoothing. Retain strong evidence recurring across at least 1% of reports.
    keys=[k for k,n in total.items()if n>=len(num)*.01 and (minus[k]+1)/(n+2)>.95]
    centers=np.stack([values[k]for k in keys]).astype('f')
    evidence=np.array([[minus[k],total[k]]for k in keys])
    # Calibrate threshold by the training gap in peak similarity, never read held labels.
    train=num[:,:,:96].astype('f')@centers.T
    score=train.max((1,2));pos=score[negative==0].max();neg=score[negative==1].min()
    assert pos<neg
    return dict(centers=centers,evidence=evidence,mid=np.float32((pos+neg)/2),width=np.float32(neg-pos))
def apply(x,learned):
    import torch
    score=(x[:,:,:96]@torch.tensor(learned['centers']).T).amax((1,2))
    p=((score-float(learned['mid']))*20/float(learned['width'])).sigmoid()
    return torch.stack([1-p,p],1)
