"""TRAIN-only aggregate context statistics. No example retrieval or lexical labels at read time."""
import numpy as np
V=151275
B=V*6
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-7)

def cues(x,offsets,sites):
    # Adjacent position, next-nearest position and flanking topics.
    # Boundary tokens are omitted and repeated queries never vote.
    j=np.searchsorted(offsets[1:],sites,side='right')
    for r in range(1,11):
        for side in [0,1]:
            u=sites+(2*side-1)*r
            ok=(u>=offsets[j])&(u<offsets[j+1])
            keep=np.flatnonzero(ok)
            keep=keep[x[u[keep]]!=x[sites[keep]]]
            addr=(2*min(2,r-1)+side)*V+x[u[keep]].astype(np.int64)
            yield keep,addr,r

def compile_counts(x,offsets,sites,target,features,guard):
    # Conditional prototype plus empirical excess of a cue above global background.
    n=70184
    size=np.bincount(target,minlength=n).astype('f')
    assert len(size)==n
    avg=features.mean(0,dtype=np.float64).astype('f')
    kc=unit(features-avg)
    dest=np.zeros((n,kc.shape[1]),'f')
    np.add.at(dest,target,kc)
    dest=unit(dest)*np.sqrt(size/(size+5))[:,None]
    pack=[]
    for ix,addr,r in cues(x,offsets,sites):
        guard()
        pack.append(target[ix]*B+addr)
    joint=np.concatenate(pack)
    key,num=np.unique(joint,return_counts=True)
    base=np.bincount(joint%B,minlength=B)/len(target)
    ratio=num/(base[key%B]*(size[key//B]+8))
    value=(np.log1p(ratio)*num/(num+2)).astype('f')
    return dict(size=size,avg=avg,dest=dest,key=key,value=value)

def predict(x,o,sites,h,K,z,guard):
    # h and sites expand all candidates per position, without selecting gold or test sites.
    assert len(sites)==len(h)
    vec=np.empty(len(h),'f')
    for j in range(0,len(h),8192):
        guard();q=slice(j,j+8192)
        vec[q]=(unit(K[sites[q]]-z['avg'])*z['dest'][h[q]]).sum(1)
    a=z['key']
    score=np.zeros(len(h),'f')
    for ix,addr,r in cues(x,o,sites):
        guard()
        key=h[ix].astype('int64')*B+addr
        where=np.minimum(len(a)-1,np.searchsorted(a,key))
        ok=a[where]==key
        score[ix[ok]]+=z['value'][where[ok]]/(r**.57)
    return vec,score
