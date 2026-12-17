"""Numeric context affinities. Center never used to form its own local context."""
import numpy as np
V=151275
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
def compile_space(g,t,guard):
    # Local lexical associations projected onto a shared sparse signed random basis.
    rg=np.random.default_rng(982)
    w=np.zeros((V,256),'f')
    for _ in range(8):
        w[np.arange(V),rg.integers(256,size=V)]+=rg.choice([-1.,1.],size=V)
    w[:2]=0
    vec=np.zeros_like(w)
    o=t['offset'];rows=np.repeat(np.arange(V),np.diff(o))
    for i in range(0,len(rows),10000):
        guard();sub=slice(i,i+10000)
        np.add.at(vec,rows[sub],w[t['col'][sub]]*t['wt'][sub,None])
    vec=unit(vec);del w
    sl=g['start'];w=g['word']
    wt=np.maximum(g['idf']-2,0)**.5
    dst=np.zeros((70184,256),'f')
    owner=np.repeat(np.arange(len(sl)-1),np.diff(sl))
    for i in range(0,len(owner),12000):
        guard();sub=slice(i,i+12000)
        np.add.at(dst,owner[sub],vec[w[sub]]*wt[w[sub],None])
    return dict(v=vec,d=dst,w=wt)

def infer(x,o,ptr,h,g,space,guard):
    # Remove query words (including heads) from each centroid before comparison.
    site=np.repeat(np.arange(len(x)),np.diff(ptr))
    v=space['v'];w=space['w'];r=space['d']
    ctx=np.zeros((len(x),v.shape[1]),'f')
    row=np.repeat(np.arange(len(o)-1),np.diff(o))
    for delta in [1,-1,2,-2,3,-3,4,-4,5,-5]:
        guard()
        b=np.arange(len(x))+delta
        ok=np.flatnonzero((b>=o[row])&(b<o[row+1]))
        ok=ok[x[ok]!=x[b[ok]]]
        for i in range(0,len(ok),16000):
            k=ok[i:i+16000];a=x[b[k]]
            ctx[k]+=v[a]*(w[a,None]/abs(delta)**.35)
    ctx=unit(ctx)
    answer=np.zeros(len(h),'f')
    for i in range(0,len(h),8192):
        guard();q=slice(i,i+8192);z=h[q];a=x[site[q]]
        st=g['start'][z];n=g['start'][z+1]-st
        dest=np.repeat(np.arange(len(n)),n)
        col=np.repeat(st-n.cumsum()+n,n)+np.arange(len(dest))
        same=np.bincount(dest,weights=(g['word'][col]==a[dest]),minlength=len(n)).astype('f')
        assert same.max()<=1
        d=r[z]-v[a]*(same*w[a])[:,None]
        d[np.linalg.norm(d,axis=1)<.0001]=0.
        answer[q]=(unit(d)*ctx[site[q]]).sum(1)
    return answer
def supervised(x,o,ptr,h,bank,guard):
    from usage_ed_v944 import cues,B
    site=np.repeat(np.arange(len(x)),np.diff(ptr))
    out=np.zeros(len(h),'f')
    keys=bank['key']
    for ix,ad,r in cues(x,o,site):
        guard()
        key=h[ix].astype(np.int64)*B+ad
        col=np.minimum(len(keys)-1,np.searchsorted(keys,key))
        ok=keys[col]==key
        out[ix[ok]]+=bank['weight'][col[ok]]/r**.57
    return out
