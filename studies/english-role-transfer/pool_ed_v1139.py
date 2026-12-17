"""Estimate missing membership by pooling other-word context from TRAIN only."""
from collections import defaultdict
import numpy as np
from morph_ed_v1094 import propose
def family(lines,tags,g,guard):
    n=0;out=[]
    for j,line in enumerate(lines):
        if not j%256:guard()
        for w in line:
            out.append(propose(w,g['tags'][tags[n]],g));n+=1
    assert n==len(tags)
    return out

def norm(x):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=1,keepdims=True))

def fit(lines,docs,z,g,B,guard):
    words=family(lines,z['g'],g,guard)
    doc=np.repeat(np.unique(docs,return_inverse=True)[1].reshape(-1),np.diff(z['o']))
    pool=defaultdict(lambda:defaultdict(list))
    missing=z['pw'].max(1)==0
    for ix in np.flatnonzero(missing&(z['cw'].max(1)>0)):
        w=words[ix]
        if w.isascii() and w.isalpha():pool[w][int(doc[ix])].append(ix)
    names=sorted(w for w,t in pool.items()if len(t)>=3)
    counts=[];hist=[]
    for w in names:
        guard();group=pool[w]
        counts.append([len(group),sum(map(len,group.values()))])
        rows=[]
        for ix in group.values():
            rows.append(np.bincount(z['c'][ix].ravel(),weights=z['cw'][ix].ravel(),minlength=len(B))/len(ix))
        hist.append(np.mean(rows,0))
    u=np.asarray(hist,'f');ix=np.argsort(-u,axis=1,kind='stable')[:,:24]
    a=norm(np.take_along_axis(u,ix,axis=1))
    P=norm(np.einsum('ij,ijk->ik',a,B[ix]))
    assert np.allclose(np.linalg.norm(P,axis=1),1,atol=1.e-5)
    assert np.all((P@P.T-np.eye(len(P)))<.99999)
    return names,dict(index=ix,weight=a,P=P,counts=np.asarray(counts)),words
