"""Fit only training partitions. All components used for scoring are shared."""
import numpy as np
from metric_ed_v1231 import learn,code,unit
from product_ed_v1232 import features,weights,ridge
from compare_ed_v1242 import moments,matrix
def row_features(X,D,G,fr,S):
    # Retain the gap even where the absolute linear response is large.
    yield S*16
    yield np.arcsinh(S*32)
    yield from matrix(X,D,G,fr)
    # Strong nonnegative alignment in each of the two prior channels.
    p=X[:,9:201];mask=p@D.T<.99999
    for j in [0,96]:
        k=slice(j,j+96)
        yield np.maximum(unit(p[:,k])@unit(D[:,k]).T,0.)**2 * mask
def training(X,y,split,D,T,wt,guard):
    win=np.zeros(len(y),'i2')
    terms=np.zeros((len(y),16,11),'f')
    seen=np.zeros(len(y),'i2')
    stats=[]
    w=weights()
    for k in range(4):
        guard()
        train=split!=k
        t=np.flatnonzero(~train)
        usable=train[T].all(1)
        tri=T[usable]
        assert train[tri].all() and not (split[tri]==k).any()
        R,meta=learn(code(X),tri,wt[usable],guard)
        B=dict(mu=code(X[train]).mean(0),trained=R)
        Z=features(X[train],B,'trained',w)
        W,b,err=ridge(Z,y[train],guard)
        del Z
        table=np.zeros((9,1662),'d')
        np.add.at(table,(X[train,:9].argmax(1),y[train]),1.)
        G=moments(None,None,table)
        fr=np.log1p(table.sum(0)).astype('f')
        for j in range(0,len(t),512):
            guard()
            h=t[j:j+512]
            F=features(X[h],B,'trained',w)
            S=F@W+b
            ix=np.argpartition(-S,15,axis=1)[:,:16]
            ix=np.take_along_axis(ix,np.argsort(-np.take_along_axis(S,ix,axis=1)),axis=1)
            assert np.array_equal(ix[:,0],S.argmax(1))
            win[h]=np.where((ix==y[h,None]).any(1),(ix==y[h,None]).argmax(1),-1)
            seen[h]+=1
            for f,a in enumerate(row_features(X[h],D,G,fr,S)):
                terms[h,:,f]=np.take_along_axis(a,ix,axis=1)
        stats.append(dict(rows=len(t),train=int(train.sum()),triplets=len(tri),fit_error=err,projection_error=meta['error']))
    assert np.isfinite(terms).all()and (seen==1).all()
    assert np.all(np.diff(terms[:,:,0],axis=1)<=0)
    return dict(features=terms,win=win),dict(part=stats,top1=int((win==0).sum()),in16=int((win>=0).sum()))
