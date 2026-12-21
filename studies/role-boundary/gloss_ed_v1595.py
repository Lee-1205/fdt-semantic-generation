"""A diagnostic reader. Context addresses carry no identifiers or labels.
The fitted bank has a lexical support constraint and externally supervised sense grouping.
"""
import numpy as np
from read_ed_v1102 import unit
from blend_ed_v1570 import parts,dispatch

METHODS=['frequency','gate','definition','missing_only','augmented','rotated','permuted','no_gate']

def neighborhood(z,o,B,guard):
    # Only previously selected 24-address fuzzy priors. No neighbor token IDs.
    from separate_ed_v1585 import surround
    out=np.empty((o[-1],96),'f')
    for j in range(0,len(out),1024):
        guard()
        q=surround(z,o,np.arange(j,min(len(out),j+1024)),B,guard)
        out[j:j+len(q)]=unit(q[:,:96]+q[:,96:])
    return out

def choose(x,neighbor,bank,model,desc,missing,tick):
    # Center directions in the training geometry. Compare full senses first.
    # In the alternate-only arm, missing equivalents cannot produce predictions.
    n=len(x);p=x[:,9:201];ctx=x[:,201:297]
    keys,back=np.unique(p,axis=0,return_inverse=True);back=back.reshape(-1)
    groups=np.full(len(keys),-1,'i')
    for start in range(0,len(keys),384):
        tick()
        a=keys[start:start+384]@bank['key'].T
        row=np.arange(len(a));win=a.argmax(1)
        peak=a[row,win];a[row,win]=-2
        ok=(peak>.9999)&(a.max(1)<.9999)
        groups[start+row[ok]]=win[ok]
    g=groups[back];o=bank['o']
    cnt=np.where(g>=0,o[g+1]-o[g],0)
    ix=np.repeat(np.arange(n),cnt)
    j=np.repeat(o[g]-cnt.cumsum()+cnt,cnt)+np.arange(len(ix))
    assert (j>=0).all() and (j<len(bank['mass'])).all()
    a=unit(ctx-bank['center'])
    a[~ctx.any(1)]=0
    # Rotate within the same prior and estimated morphology for a negative control.
    order=np.lexsort((np.arange(n),x[:,:9].argmax(1),g))
    joint=np.column_stack((g[order],x[order,:9]))
    heads=np.r_[0,1+np.flatnonzero(np.any(joint[:-1]!=joint[1:],1))]
    donor=np.arange(n)
    donor[order]=np.roll(order,-1);donor[order[np.r_[heads[1:],n]-1]]=order[heads]
    assert np.array_equal(g,g[donor])
    val=dispatch(parts(x,model),model['diverse'])
    out=np.empty((len(ix),len(METHODS)),'f')
    # Control reassignment is fixed across the stream and independent of labels.
    # Within a family, keep the same supported alternative set and missing mask.
    mapping=np.arange(len(desc))
    valid=bank['valid']
    rng=np.random.default_rng(1594)
    for l,h in zip(o[:-1],o[1:]):
        if h==l+1:continue
        for eligible in [True,False]:
            ids=np.flatnonzero((valid[l:h]==eligible)&desc[l:h].any(1))+l
            if len(ids)>1:
                order=rng.permutation(ids);mapping[order]=np.roll(order,1)
    assert np.array_equal(valid,valid[mapping])
    for r in range(0,len(ix),4096):
        tick()
        sl=slice(r,r+4096);u=ix[sl];b=j[sl]
        freq=np.log1p(bank['mass'][b])
        cos=lambda X,Y:np.einsum('ij,ij->i',X,Y)
        c=cos(a[u],bank['context'][b])
        evidence=cos(neighbor[u],desc[b])
        shuffled=cos(neighbor[u],desc[mapping[b]])
        alt=cos(neighbor[donor[u]],desc[b])
        shuf=cos(a[donor[u]],bank['context'][b])
        kind=bank['sign'][b]
        base=.5*freq+6*c
        old=base+2*kind*val[u,4]
        out[sl]=np.column_stack([freq,old,.5*freq+6*evidence,old+6*evidence*missing[b],
            old+6*evidence,.5*freq+6*shuf+2*kind*val[donor[u],4]+6*alt,old+6*shuffled,base+6*evidence])
    assert np.isfinite(out).all()
    def winner(ok):
        z=np.full((n,len(METHODS)),-1,'i')
        for col in range(len(METHODS)):
            tick()
            mx=np.full(n,-np.inf,'f')
            v=out[:,col];np.maximum.at(mx,ix[ok],v[ok])
            # Ordered candidates. Consistent first tie break.
            k=np.flatnonzero(ok&(v==mx[ix]))
            if len(k):
                first=k[np.r_[True,np.diff(ix[k])>0]]
                z[ix[first],col]=j[first]
        return z
    return dict(full=winner(np.ones(len(j),bool)),alternative=winner(bank['valid'][j]),group=g,
            donor=donor.astype('i'),strength=val[:,5].astype('f'))
