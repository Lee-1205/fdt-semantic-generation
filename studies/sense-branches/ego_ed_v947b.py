"""V947: word-specific fuzzy communities from anonymous TRAIN sentences.
No tagged positions, dictionary entries, preset meanings or number of children.
All edge, length and repeatability thresholds are explicit modeling assumptions.
"""
import numpy as np

def train(x,o,ok,guard):
    V=len(ok);rg=np.random.default_rng(947)
    sentence=np.repeat(np.arange(len(o)-1),np.diff(o))
    code=np.unique(sentence*V+x)
    df=np.bincount(code%V,minlength=V)
    vocab=np.flatnonzero(ok&(df>=4))
    addr=np.full(V,-1,'i');addr[vocab]=np.arange(len(vocab))
    assert len(vocab)<12500
    ids=addr[x]
    # Binary sentence-count graph.
    m=len(vocab)
    jnt=np.zeros((m,m),np.uint16)
    for t,(l,r)in enumerate(zip(o,o[1:])):
        if not t%512:guard()
        a=np.unique(ids[l:r]);a=a[a>=0]
        jnt[a[:,None],a]+=1
    assert np.array_equal(np.diag(jnt),df[vocab])
    f=df[vocab].astype('f')
    np.fill_diagonal(jnt,0)
    N=len(o)-1
    # Query all words. Rare cues require two independent sentences per edge.
    ptr=[0];members=[];strength=[];block=[];total=0;support=[]
    for i,w in enumerate(vocab):
        if not i%100:guard()
        z=np.flatnonzero(jnt[i]>=2)
        val=jnt[i,z].astype('f')
        q=np.log(val*N/(f[i]*f[z]))*val/(val+3)
        z,q=z[q>.45],q[q>.45]
        if len(z)>=2:
            guard()
            # Edges within the neighborhood are based on repeated co-use;
            # query spelling cannot occur as a node or vote.
            a=jnt[z[:,None],z].astype('f')
            b=np.log(np.maximum(a,1)*N/(f[z,None]*f[z]))*a/(a+3)
            b[(a<2)|(b<.55)]=0
            s=b.sum(1);b/=np.maximum(1.,s[:,None]*s)**.25
            live=np.flatnonzero(s>0)
            label=np.arange(len(z))
            for step in range(8):
                changed=False
                for j in rg.permutation(live):
                    y=np.bincount(label,weights=b[j],minlength=len(z))
                    h=y.argmax()
                    if y[h]>y[label[j]]+1.e-7:label[j]=h;changed=True
                if not changed:break
            c,inv,cnt=np.unique(label[live],return_inverse=True,return_counts=True)
            # A previously shared label can be abandoned at the sweep limit.
            # Do not count that label as a discovered multi-neighbor group.
            live=live[cnt[inv.flatten()]>=2]
            c,inv,cnt=np.unique(label[live],return_inverse=True,return_counts=True)
            assert np.all(cnt>=2)
            if len(live):
                members.extend(vocab[z[live]])
                strength.extend(q[live])
                block.extend(total+inv.flatten())
                support.extend(cnt)
                total+=len(c)
        ptr.append(len(members))
    # Permute membership inside each query only. Preserve degree and support.
    ptr=np.array(ptr)
    null=np.array(block,'i')
    for l,r in zip(ptr,ptr[1:]):rg.shuffle(null[l:r])
    return dict(ptr=ptr,word=vocab,addr=addr,neighbor=np.array(members,'i'),
        weight=np.array(strength,'f'),cluster=np.array(block,'i'),null=null,
        support=np.array(support,'i'),df=df)

def read(x,o,g,guard):
    # Each cue can carry a different meaning for each query. No stored example.
    freq=np.bincount(x,minlength=len(g['addr']))
    order=np.argsort(x,kind='stable');seq=np.r_[0,freq.cumsum()]
    sentence=np.repeat(np.arange(len(o)-1),np.diff(o))
    source=[];where=[];rate=[];hit=[]
    for k,w in enumerate(g['word']):
        if k%80==0:guard()
        l,r=g['ptr'][k:k+2]
        if l==r or not freq[w]:continue
        cue=g['neighbor'][l:r]
        assert w not in cue
        sites=order[seq[w]:seq[w+1]]
        s=sentence[sites]
        owner=np.repeat(sites,o[s+1]-o[s])
        size=o[s+1]-o[s]
        u=np.repeat(o[s]-size.cumsum()+size,size)+np.arange(len(owner))
        col=np.minimum(len(cue)-1,np.searchsorted(cue,x[u]))
        found=cue[col]==x[u]
        if not found.any():continue
        a=owner[found];b=l+col[found];d=np.abs(a-u[found])
        source.extend(a);where.extend(b);hit.extend(u[found])
        rate.extend(g['weight'][b]/np.sqrt(d+1))
    return dict(site=np.array(source,'i'),edge=np.array(where,'i'),
                votes=np.array(rate,'f'),neighbor_position=np.array(hit,'i'))
