"""Read fuzzy memory at independent ranges. No lexeme string or surface ID.
A masked position and every identical prior are excluded from longer ranges.
Only retained sentences in the same document strictly before the query are used
for history. Current-sentence windows are bidirectional, as in the base codec.
"""
import numpy as np
from read_ed_v1102 import unit
from signed_ed_v1107 import neighbours,features
from calibrate_ed_v1576 import candidates
RANGES=((1,3),(4,16),(17,64))
SCALES=('kc','direction','sentence_far','past1_3','past4_16','past17_64')
METHODS=['freq','local','sentence','past3','past16','past64','drop_history',
         'foreign_history','drop_distant','prior_only','history_only','drop_local','drop_sentence']
def bounds(o,doc,s,p):
    assert len(doc)==len(o)-1 and len(np.unique(doc))==1+np.count_nonzero(np.diff(doc))
    d0=np.maximum.accumulate(np.where(np.r_[True,doc[1:]!=doc[:-1]],np.arange(len(doc)),0))[s]
    zones=[[(o[s],np.maximum(o[s],p-5)),(np.minimum(o[s+1],p+6),o[s+1])]]
    zones.extend([[(o[np.maximum(d0,s-hi)],o[np.maximum(d0,s-lo+1)])] for lo,hi in RANGES])
    return zones,s-d0

def spaced(index,v,o,doc,s,p,guard):
    # Float64 accumulation first and normalization only after subtracting repeated priors.
    assert index.ndim==1 and len(index)==o[-1]
    N=len(index);code=index.astype('i8')*(N+1)
    order=np.sort(code+np.arange(N))
    anchored=code[p];zones,depth=bounds(o,doc,s,p)
    spans=sorted(set(np.concatenate([x for zone in zones for pair in zone for x in pair]).tolist()))
    # A cumulative sum over queries at endpoints, streamed to keep memory bounded.
    cuts=np.array(sorted(set(spans)|{0,N}))
    sums=np.zeros((len(cuts),v.shape[1]),'d')
    for i in range(0,len(cuts)-1,4096):
        guard()
        j=min(i+4096,len(cuts)-1)
        vals=v[index[cuts[i]:cuts[j]]]
        sums[i+1:j+1]=np.add.reduceat(vals,cuts[i:j]-cuts[i],axis=0,dtype=np.float64)
    np.cumsum(sums,out=sums,axis=0)
    result=[]
    for zone in zones:
        guard()
        acc=np.zeros((len(p),v.shape[1]),'d')
        for a,b in zone:
            assert (a<=b).all()
            reps=np.searchsorted(order,anchored+b)-np.searchsorted(order,anchored+a)
            acc+=sums[np.searchsorted(cuts,b)]-sums[np.searchsorted(cuts,a)]-reps[:,None]*v[index[p]]
        acc[np.linalg.norm(acc,axis=1)<1e-8]=0
        result.append(unit(acc).astype('f'))
    return result,depth

def extract(z,b,p,B,tick,guard,prior=None):
    o,doc=b['o'],b['doc']
    s=neighbours(z['mark'],o)
    # Packed patterns allow exact equality tests without comparing text.
    r=np.ascontiguousarray(np.column_stack((z['p'],z['pw'].view('i2'))))
    assert r.dtype==np.int16 and r.shape==(len(s),48)
    _,ix,ids,cnt=np.unique(r.view('V96').ravel(),return_index=True,return_inverse=True,return_counts=True)
    ids=ids.ravel();tick()
    V=np.zeros((len(ix),96),'f')
    matrix=unit(B[:,96:])
    for k in range(0,len(ix),1024):
        guard();i=ix[k:k+1024]
        V[k:k+1024]=unit(np.einsum('ni,nid->nd',z['pw'][i].astype('f'),matrix[z['p'][i]]))
    ok=V.any(1)
    if prior is None:
        center=np.average(V[ok],axis=0,weights=cnt[ok]).astype('f')
        prior=dict(keys=r[ix],counts=cnt,center=center)
        freq=cnt
    else:
        f={m.tobytes():int(t)for m,t in zip(prior['keys'],prior['counts'])}
        freq=np.array([f.get(m.tobytes(),0) for m in r[ix]])
    V[ok]=unit(V[ok]-prior['center'])/np.sqrt(1+freq[ok,None]/100)
    x,depth=spaced(ids,V,o,doc,s[p],p,guard)
    local=np.empty((len(p),192),'f')
    for k in range(0,len(p),512):
        tick()
        q=features(z,o,s,p[k:k+512],B)
        local[k:k+512]=np.column_stack([q[:,201:297],q[:,393:489]])
    X=[local[:,:96].copy(),local[:,96:].copy()]+x
    assert not any(np.any(a[depth==0]) for a in X[3:])
    return X,depth,doc[s[p]],prior

def norm(x,m,local):
    w=unit(x-m)
    if not local:w[~x.any(1)]=0.
    return w

def summarize(X,y,h,gloss,tick):
    cnt=np.bincount(y,minlength=len(h))
    out=dict(cnt=cnt,gloss=gloss)
    _,ix=np.unique(h,return_inverse=True);ix=ix.ravel()
    for k,x in enumerate(X):
        tick()
        mu=x.mean(0) if k<2 else np.zeros(96,'f')
        S=np.zeros((len(h),96),'f')
        np.add.at(S,y,norm(x,mu,k<2))
        T=np.zeros_like(S);np.add.at(T,ix,S)
        out['m%d'%k]=mu
        out['a%d'%k]=unit(S)
        out['b%d'%k]=unit(T[ix]-S)
    return out

def design(M,X,u,j,foreign=None):
    c=M['cnt'][j];g=M['gloss'][j]
    out=[np.log1p(c),np.log1p(g),np.log1p(c+g),c>0,g>0,c>1,c>4]
    for k,x in enumerate(X):
        z=norm(x[foreign[u] if foreign is not None and k>=3 else u],M['m%d'%k],k<2)
        sim=np.einsum('ij,ij->i',z,M['a%d'%k][j])
        cross=np.einsum('ij,ij->i',z,M['b%d'%k][j])
        out.extend([sim,sim*(c>1),sim*(c>4),sim*np.log1p(c),cross])
    return np.column_stack(out)

def fit(X,mapping,bank,h,gloss,tick):
    y=mapping['training'];F=mapping['fold'];doc=mapping['doc']
    off=bank['o'];cnt=np.diff(off);grp=np.searchsorted(off,y,side='right')-1
    d=7+5*len(X);H=np.zeros((d,d));rhs=np.zeros(d)
    n=0;wt=0.
    for k in range(5):
        tick()
        assert not set(doc[F==k])&set(doc[F!=k])
        M=summarize([a[F!=k] for a in X],y[F!=k],h,gloss,tick)
        l=np.flatnonzero((F==k)&(cnt[grp]>1))
        i,j=candidates(grp[l],off)
        u=l[i];use=y[u]!=j;u=u[use];j=j[use]
        n+=len(j)
        for a in range(0,len(j),4096):
            tick()
            r=slice(a,a+4096);q=u[r];w=1./(cnt[grp[q]]-1)
            delta=design(M,X,q,y[q])-design(M,X,q,j[r])
            H+=(delta.T*w)@delta;rhs+=w@delta;wt+=w.sum()
        del M
    assert n==137611 and abs(wt-32635)<1.e-6
    coef=[];res=[]
    for b in (17,22,27,32,37):
        tick(1,1)
        L=H[:b,:b]+10*np.eye(b)
        v=np.linalg.solve(L,rhs[:b])
        res.append(float(np.linalg.norm(L@v-rhs[:b])/np.linalg.norm(rhs[:b])))
        coef.append(np.pad(v,(0,d-b)))
    assert max(res)<1.e-8
    M=summarize(X,y,h,gloss,tick)
    M.update(o=off,valid=bank['valid'],coef=np.vstack(coef))
    return M,dict(comparisons=n,weight=wt,residual=res)

def donors(depth,doc):
    # Permute histories across different documents in coarse depth bands.
    b=np.searchsorted([0,3,16,64],depth)
    out=np.arange(len(b))
    for k in np.unique(b):
        ix=np.flatnonzero(b==k)
        q=ix[np.argsort(doc[ix],kind='stable')]
        shift=np.unique(doc[q],return_counts=True)[1].max()
        assert 2*shift<=len(q)
        out[q]=np.roll(q,shift)
    assert np.all(doc[out]!=doc) and np.array_equal(b[out],b) and len(set(out))==len(out)
    return out

def choose(X,group,M,swap,tick):
    c=M['coef'];ix,j=candidates(group,M['o'])
    score=np.empty((len(j),len(METHODS)),'f')
    for k in range(0,len(j),4096):
        tick()
        sl=slice(k,k+4096);u=ix[sl];a=j[sl]
        d=design(M,X,u,a)
        e=design(M,X,u,a,swap)
        assert np.array_equal(e[:,:22],d[:,:22])
        h=d*c[-1]
        score[sl]=np.column_stack([M['cnt'][a]+M['gloss'][a],d@c.T,h[:,:22].sum(1),e@c[-1],
                  h[:,:17].sum(1),h[:,:7].sum(1),h[:,22:].sum(1),
                  h[:,:7].sum(1)+h[:,17:].sum(1),h[:,:17].sum(1)+h[:,22:].sum(1)])
    assert np.isfinite(score).all()
    def select(allow):
        pred=np.full((len(group),len(METHODS)),-1,'i')
        for c,v in enumerate(score.T):
            tick();mx=np.full(len(group),-np.inf,'f')
            np.maximum.at(mx,ix[allow],v[allow])
            k=np.flatnonzero(allow&(v==mx[ix]))
            if len(k):
                first=k[np.r_[True,np.diff(ix[k])!=0]]
                pred[ix[first],c]=j[first]
        return pred
    return dict(full=select(np.ones(len(j),bool)),alternative=select(M['valid'][j]))
