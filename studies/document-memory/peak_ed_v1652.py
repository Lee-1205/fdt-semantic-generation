"""A sentence-resolved diagnostic. Fixed embeddings, no tuning or gradient.
Use training context directions, including cases with only gloss annotations.
"""
import numpy as np
from read_ed_v1102 import unit
from calibrate_ed_v1576 import candidates
METHODS=['freq','mean','peak','drop','shuffle','peak_only','mean_only','definition_only','kc_only','peak_no_definition']
def stage(f,p,B,M,tick):
    # Aggregate all unique fuzzy priors in each prior sentence with training IDF.
    # Independent of candidate ID. Ignore every recurrence of the addressed prior.
    q=np.ascontiguousarray(np.column_stack((f['p'],f['pw'].view('i2'))))
    _,ix,back=np.unique(q.view('V96').ravel(),return_index=True,return_inverse=True)
    back=back.ravel();keys=q[ix]
    freq={a.tobytes():t for a,t in zip(M['keys'],M['counts'])}
    cnt=np.array([freq.get(a.tobytes(),0)for a in keys])
    weight=np.clip(np.log(M['counts'].sum()/np.maximum(1,cnt))-4,0,6).astype('f')
    V=[]
    for k in range(2):
        U=unit(B[:,96*k:96*(k+1)])
        a=np.zeros((len(ix),96),'f')
        for t in range(0,len(ix),512):
            tick()
            j=ix[t:t+512]
            a[t:t+512]=unit(np.einsum('ni,nid->nd',f['pw'][j].astype('f'),U[f['p'][j]]))
        V.append(a*weight[:,None])
    o=f['o'];doc=f['doc']
    begin=np.maximum.accumulate(np.where(np.r_[True,doc[1:]!=doc[:-1]],np.arange(len(doc)),0))
    si=np.searchsorted(o,p,side='right')-1
    assert np.array_equal(si,f['last']) and np.array_equal(doc[si],np.arange(len(p)))
    length=np.minimum(si-begin[si],64)
    ids=np.repeat(np.arange(len(p)),length)
    sent=np.repeat(si-length.cumsum(),length)+np.arange(len(ids))
    assert np.all(doc[sent]==ids) and np.all((si[ids]-sent>=1)&(si[ids]-sent<=64))
    n=np.diff(o)[sent]
    sn=np.repeat(np.arange(len(sent)),n)
    tk=back[np.repeat(o[sent]-n.cumsum()+n,n)+np.arange(len(sn))]
    m=tk!=back[p[ids[sn]]];sn=sn[m];tk=tk[m]
    # Dictionary-level detection of repeats is unnecessary for max pooling.
    values=[]
    for x in V:
        a=np.zeros((len(ids),96),'f')
        np.add.at(a,sn,x[tk])
        values.append(unit(a));tick()
    return np.r_[0,length.cumsum()],values

def run(f,p,g,B,M,bank,gloss,proto,tick):
    o,(v,w)=stage(f,p,B,M,tick)
    valid=bank['valid']
    base=M['cnt']+M['gloss']
    # 491 excluded annotations leave 31 inventory entries with no retained mass.
    # Zero is a legal count for log1p. No imputation, backfill or removal.
    assert np.all(base>=0) and (base==0).sum()==31
    z=np.full((len(g),len(METHODS)),-1,'i')
    alt=z.copy()
    donor=np.random.default_rng(1650).permutation(len(g))
    x,y=candidates(g,M['o'])
    raw=np.zeros((len(x),len(METHODS)),'f')
    u=unit(bank['context']+bank['cross'])
    a=unit(v-proto['pooled_center']);a[~v.any(1)]=0
    for i in range(len(g)):
        if not i%32:tick()
        loc=np.flatnonzero(x==i);j=y[loc]
        if not len(j):continue
        # KC cosine, alias-filtered definitions, and natural pooled evidence.
        def parts(m):
            sl=slice(o[m],o[m+1])
            D=v[sl]@gloss[j].T
            K=w[sl]@u[j].T
            L=a[sl]@proto['pooled'][j].T
            assert len(D)>0
            # Average only available predictors. No semantic labels used here.
            Z=(D+K+L)/(1.+gloss[j].any(1)+proto['pooled'][j].any(1))
            D=D-D.mean(1,keepdims=True);K=K-K.mean(1,keepdims=True)
            Z=Z-Z.mean(1,keepdims=True);LK=K+L-L.mean(1,keepdims=True)
            peak=lambda q:q.max(0)
            return Z.mean(0),peak(Z),peak(D),peak(K),peak(LK)
        avg,peak,d,k,nog=parts(i);shift=parts(donor[i])[1]
        prior=.5*np.log1p(base[j])
        raw[loc]=np.column_stack([base[j],prior+6*avg,prior+6*peak,prior,prior+6*shift,
                                  peak,avg,d,k,nog])
        z[i]=j[raw[loc].argmax(0)]
        r=loc[valid[j]]
        if len(r):alt[i]=y[r[raw[r].argmax(0)]]
    assert np.isfinite(raw).all() and np.array_equal(z[:,0],z[:,3])
    return dict(full=z,alternative=alt,group=g,depth=f['last']-np.r_[0,f['last'][:-1]+1],donor=donor),dict(site=x,candidate=y,score=raw)
