"""Learn a variable number of topical fuzzy sets from untagged TRAIN sentences.
Shared evidence is discounted for rare pairs. No WordNet or class labels here.
"""
import numpy as np
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-7)
def fit(x,o,vocab,guard):
    rg=np.random.default_rng(916)
    n=len(o)-1
    valid=np.array([s.isalpha() and len(s)>1 for s in vocab])
    pos=np.repeat(np.arange(n),np.diff(o))
    df=np.bincount(np.unique(pos*len(vocab)+x)%len(vocab),minlength=len(vocab))
    keep=valid&(df>=8)&(df<.06*n)
    words=np.flatnonzero(keep)
    N=len(words)
    assert 100<N<8200
    addr=np.full(len(df),-1,'i');addr[words]=np.arange(N)
    u=addr[x]
    # Binary document incidence, one count per sentence.
    joint=np.zeros((N,N),np.float32)
    for i,(l,h) in enumerate(zip(o,o[1:])):
        if i%500==0:guard()
        v=np.unique(u[l:h]);v=v[v>=0]
        joint[v[:,None],v]+=1
    np.fill_diagonal(joint,0)
    freq=df[words].astype('f')
    graph=[];idx=[];weights=[]
    for l in range(0,N,128):
        guard();v=joint[l:l+128]
        a=np.maximum(np.log(np.maximum(v,1)*n/freq/freq[l:l+128,None]),0)*v/(v+5)
        joint[l:l+128]=a
        for row in a:
            k=np.flatnonzero(row>=1.15)
            idx.append(k);weights.append(row[k])
    count=np.array(list(map(len,idx)))
    # Weighted asynchronous label propagation with no assigned topics or target sizes.
    # Soft links below re-attach the unresolved fringe instead of awarding singleton topics.
    ids=np.arange(N);best=np.zeros(N,'f')
    for turn in range(12):
        guard();changed=0
        for j in rg.permutation(N):
            if count[j]==0:continue
            k=ids[idx[j]]
            np.add.at(best,k,weights[j])
            v=k[best[k].argmax()]
            if best[v]>best[ids[j]]+1.e-6:ids[j]=v;changed+=1
            best[k]=0
        if not changed:break
    centers=np.flatnonzero(np.bincount(ids,minlength=N)>=3)
    link=np.zeros((N,len(centers)),np.float32)
    for i,k in enumerate(centers):link[ids==k,i]=1
    scale=link.sum(0).clip(1)**.5
    # Direct neighbors and two-hop votes. Membership is not truncated to a fixed k.
    for l in range(0,N,256):
        guard()
        a=joint[l:l+256];a/=np.maximum(a.sum(-1,keepdims=True),1e-7)
    def smooth(z):
        out=np.empty_like(z)
        for l in range(0,N,256):
            guard()
            out[l:l+256]=joint[l:l+256]@z
        return out
    v=smooth(link/scale)
    bank=unit(.45*link/scale+unit(v)+unit(smooth(v)))
    return dict(bank=bank,addr=addr,word=words,cluster=ids,centers=centers,idf=np.log(n/(freq+1)).astype('f'),passes=turn+1)

def context(ids,bank):
    # Center removed, including repeated occurrences of its spelling in this sentence.
    v=bank['addr'][ids]
    ok=v>=0
    h=bank['bank'][v]*bank['idf'][v,None]*ok[:,None]
    _,inv,cnt=np.unique(v,return_inverse=True,return_counts=True)
    return unit(h.sum(0,keepdims=True)-h*cnt[inv.flatten(),None].astype('f'))
