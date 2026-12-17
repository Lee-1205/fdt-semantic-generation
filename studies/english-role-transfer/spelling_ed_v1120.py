"""Decode English from an ordered packet of role vectors. All tables are fixed from TRAIN."""
import numpy as np
def spelling(w,tag,rules):
    if not w.isascii() or not w.isalpha():return w
    for j in range(min(len(w),4),-1,-1):
        k=tag,w[-j:]if j else ''
        if k not in rules:continue
        d,a=rules[k]
        if d<len(w):return w[:len(w)-d]+a
    return w

def classify(X,U,lemma,rules,guard):
    scores=[];roots=[]
    data=X.reshape(-1,337)
    for i in range(0,len(data),384):
        guard()
        z=data[i:i+384]
        q=z@U['D'].T
        a=z[:,:192]@lemma['W'].T
        assert np.isfinite(q).all() and np.isfinite(a).all()
        scores.append(U['y'][q.argmax(1)])
        # When P is missing the factorized route abstains.
        roots.append(np.where(np.linalg.norm(z[:,:192],axis=1)>0,a.argmax(1),-1))
    ids=np.concatenate(roots);mark=data[:,192:241].argmax(1)
    text=[spelling(rules[0][j],int(g),rules[1])if j>=0 else '' for j,g in zip(ids,mark)]
    return np.concatenate(scores).astype('i2').reshape(X.shape[:-1]),np.array(text).reshape(X.shape[:-1])
