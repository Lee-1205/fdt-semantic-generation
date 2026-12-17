"""Position-specific substitution profiles learned from untagged train forms.
No reference sentences, training labels, static sense inventory or maximum
number of substitute classes. Context features cross neither boundary.
"""
import numpy as np

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-7)

def sides(x,o):
    s=np.repeat(np.arange(len(o)-1),np.diff(o))
    for d in range(1,7):
        i=np.flatnonzero((s[d:]==s[:-d])&(x[d:]!=x[:-d]))
        for k in (0,1):
            a,b=(i,i+d)if k else(i+d,i)
            yield min(2,d-1)*2+k,a,b,1./np.sqrt(d)

def fit(x,o,ok,guard):
    V=len(ok)
    freq=np.bincount(x,minlength=V)
    target=np.flatnonzero(ok&(freq>=4))
    assert len(target)<12500
    slot=np.full(V,-1,'i');slot[target]=np.arange(len(target))
    codes=[];N=len(target)
    for k,a,b,_ in sides(x,o):
        guard()
        i=slot[x[a]];keep=(i>=0)&(freq[x[b]]>=2)
        codes.append((k*V+x[b[keep]].astype('int64'))*N+i[keep])
    pairs,num=np.unique(np.concatenate(codes),return_counts=True)
    del codes
    # Positive evidence relative to positional background. Count shrinkage.
    r=pairs//N;c=pairs%N
    counts=np.bincount(r,weights=num,minlength=6*V)
    marg=np.bincount((r//V)*N+c,weights=num,minlength=6*N).reshape(6,N)
    expected=marg[r//V,c]*counts[r]/marg.sum(1)[r//V]
    val=np.maximum(0,np.log((num+.03)/(expected+.03)))*num/(num+2)
    keep=val>.15
    ptr=np.r_[0,np.bincount(r[keep],minlength=6*V).cumsum()]
    return dict(ptr=ptr,value=val[keep].astype('f'),target=target,col=c[keep].astype('i'),
                frequency=freq,slot=slot)

def expand(offset,q):
    a=offset[q];n=offset[q+1]-a
    i=np.repeat(np.arange(len(q)),n)
    return i,np.repeat(a-n.cumsum()+n,n)+np.arange(len(i))

def respond(x,o,g,guard):
    # Proposals for what could replace an occurrence. Exclude the original word.
    V=len(g['slot']);N=len(g['target'])
    signals=[]
    for l,a,b,u in sides(x,o):
        signals.append((a,x[b]+l*V,np.full(len(a),u,'f')))
    a,q,wt=(np.concatenate(z)for z in zip(*signals))
    ix=np.argsort(a);a=a[ix];q=q[ix];wt=wt[ix]
    # Sparse exact storage after adaptive strength threshold. Same selection
    # criterion for every token. No fixed number of outputs per context.
    keys=[];v=[];own=[]
    for i in range(0,len(x),256):
        if not i%2048:guard()
        h=min(i+256,len(x))
        lo,hi=np.searchsorted(a,[i,h])
        j,z=expand(g['ptr'],q[lo:hi])
        mat=np.zeros((h-i,N),'f')
        np.add.at(mat,(a[lo+j]-i,g['col'][z]),wt[lo+j]*g['value'][z])
        slot=g['slot'][x[i:h]]
        mask=slot>=0
        mat[np.flatnonzero(mask),slot[mask]]=0.
        threshold=mat.max(1,keepdims=True)*.65
        u,b=np.where((mat>=threshold)&(mat>0))
        keys.append(b.astype('i'));v.append(mat[u,b]);own.append(u+i)
    pos=np.concatenate(own);col=np.concatenate(keys)
    ptr=np.r_[0,np.bincount(pos,minlength=len(x)).cumsum()]
    val=np.concatenate(v)**3
    den=np.bincount(pos,weights=val,minlength=len(x))
    assert not (g['target'][col]==x[pos]).any()
    return dict(ptr=ptr,col=col,prob=(val/den[pos]).astype('f'))
