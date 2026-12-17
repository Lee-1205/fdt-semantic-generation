"""Unlabeled English distribution fit. Learn sparse phrase-level associations on nested training samples."""
import numpy as np
V=151275
def fit(x,o,bucket,part,guard):
    rows=np.flatnonzero(part<bucket)
    keep=np.repeat(part<bucket,np.diff(o))
    w=x[keep];n=np.diff(o)[rows]
    count=np.bincount(w,minlength=V)
    good=(count>=3)&(count<.013*len(w))
    good[:2]=False
    end=np.repeat(np.cumsum(n,dtype=np.int32),n)
    pairs=[]
    for j in range(1,6):
        guard()
        p=np.flatnonzero((np.arange(len(w)-j,dtype='i')+j<end[:-j]) & good[w[:-j]] & good[w[j:]] & (w[:-j]!=w[j:]))
        a=w[p];b=w[p+j]
        pairs.append(np.minimum(a,b).astype('int64')*V+np.maximum(a,b))
    pair=np.concatenate(pairs)
    del pairs,end
    guard()
    keys,val=np.unique(pair,return_counts=True)
    del pair
    ix=val>=2
    keys=keys[ix];val=val[ix].astype('f')
    l=(keys//V).astype('i');r=(keys%V).astype('i')
    score=np.log((len(w)/10.)*val/(count[l]*count[r]))
    score=np.maximum(score,0.)*np.sqrt(val/(val+10))*(val/(val+2))
    good=score>0
    a=np.r_[l[good],r[good]];b=np.r_[r[good],l[good]]
    v=np.tile(score[good],2)
    guard()
    perm=np.lexsort((b,-v,a))
    starts=np.r_[0,np.cumsum(np.bincount(a,minlength=V))]
    mask=np.arange(len(perm))-starts[a[perm]]<48
    k=perm[mask];ids=a[k];col=b[k];value=v[k].astype('f')
    value/=np.sqrt(np.bincount(ids,weights=value**2,minlength=V)[ids])
    addr=np.r_[0,np.cumsum(np.bincount(ids,minlength=V))]
    guard()
    return dict(offset=addr,col=col,wt=value,count=count),dict(rows=len(rows),tokens=len(w),edges=len(value),active=int((np.diff(addr)>0).sum()))
