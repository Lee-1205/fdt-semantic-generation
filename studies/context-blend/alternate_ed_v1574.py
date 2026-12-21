"""A diagnostic reader. Context addresses carry no identifiers or labels.
The fitted bank has a lexical support constraint and externally supervised sense grouping.
"""
import numpy as np
from read_ed_v1102 import unit
from blend_ed_v1570 import parts,dispatch

METHODS=['frequency','context','combined','gate','other_lexemes','gate_only','raw_prior','shuffled']
def choose(x,bank,model,tick):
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
    for r in range(0,len(ix),4096):
        tick()
        sl=slice(r,r+4096);u=ix[sl];b=j[sl]
        freq=np.log1p(bank['mass'][b])
        cos=lambda X,Y:np.einsum('ij,ij->i',X,Y)
        c=cos(a[u],bank['context'][b])
        cross=cos(a[u],bank['cross'][b])
        shuf=cos(a[donor[u]],bank['context'][b])
        kind=bank['sign'][b]
        base=.5*freq+6*c
        out[sl]=np.column_stack([freq,c,base,base+2*kind*val[u,4],
          .5*freq+6*cross,.5*freq+2*kind*val[u,4],base+2*kind*val[u,0],
          .5*freq+6*shuf+2*kind*val[donor[u],4]])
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

def read_roles(panel,cls,z,tags,negvec,tick):
    from link_ed_v1463 import Evidence
    a=Evidence(panel,cls);n=len(a.o)-1
    roles=np.zeros((n,9,192),'f');detail=np.zeros((n,4,192),'f')
    style=np.zeros((n,4),'i');scope=np.zeros((n,6),'?')
    ok=np.zeros(n,'?');objects=[];sites=[]
    tick()
    for k,(l,r)in enumerate(zip(a.o,a.o[1:])):
        noun=lambda role:l+int(a.rel[role][l:r].argmax())
        sub,verb,obj,det=map(noun,['nsubj','root','obj','det'])
        objects.append(obj);sites.append([sub,verb,obj,det])
        neg=bool((z['P'][l:r]@negvec>.9999).any())
        # Scope of this grammar is one subject, a simple past or did-not,
        # determiner, modifier, head, and an optional postposed time adjunct.
        if not (l==sub and verb==sub+1+2*neg and verb+1==det and det+2==obj and r-obj in [1,2]):continue
        if neg and z['P'][verb-1]@negvec<.9999:continue
        ok[k]=True
        style[k,2:]=[neg,tags[z['g'][obj]]=='NNS']
        scope[k,:3]=True
        roles[k,[3,5,6,7]]=z['res'][[sub,verb,obj,det]]
        detail[k,0]=z['res'][obj-1]
        if r==obj+2:
            roles[k,8]=z['res'][obj+1];ok[k]&=bool(roles[k,8].any())
    return dict(roles=roles,detail=detail,valid=ok,style=style,scope=scope,names=np.zeros((n,9),'?')),np.array(objects),np.array(sites)
