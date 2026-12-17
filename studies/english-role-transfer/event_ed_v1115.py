"""Directed event reader from fuzzy values plus predicted grammar. No token IDs."""
import numpy as np
from read_ed_v1102 import unit

def states(z,B,guard):
    assert set(z)=={'p','pw','c','cw','g','o'}
    o=z['o'];n=len(z['p'])
    assert o[0]==0 and o[-1]==n and (np.diff(o)>0).all()
    s=np.repeat(np.arange(len(o)-1),np.diff(o))
    G=np.eye(49,dtype='f')[z['g']]
    def mix(key,bank):
        V=np.empty((n,bank.shape[1]),'f')
        for i in range(0,n,1024):
            guard();r=slice(i,i+1024)
            V[r]=unit(np.einsum('ij,ijk->ik',z[key+'w'][r].astype('f'),bank[z[key][r]]))
        return V
    P=mix('p',B);C=mix('c',unit(B[:,96:]))
    return dict(P=P,C=C,G=G,o=o,s=s)

def arms(t,k):
    g=t['G'];p=t['P'];c=t['C'];s=t['s'];o=t['o']
    i=np.arange(len(g))
    def side(sign):
        effect=np.zeros_like(g)
        for d in range(1,7):
            j=i+sign*d
            valid=(j>=o[s])&(j<o[s+1])
            effect[valid]+=g[j[valid]]/d
        return effect
    l,r=side(-1),side(1)
    # Equidistant neighbours and absolute distances in the symmetric arm.
    q=[g,l+r]
    if k!='sym':q.append(l-r)
    if k!='grammar':q.extend([p,c])
    return np.column_stack(q)

def pairs(t,center):
    o=t['o'];s=t['s'][center];n=np.diff(o)[s]
    ix=np.repeat(np.arange(len(n)),n)
    u=center[ix];v=o[s[ix]]+np.arange(len(ix))-np.repeat(n.cumsum()-n,n)
    assert np.array_equal(t['s'][u],t['s'][v])
    return ix,u,v

def edge(t,u,v,k):
    g=t['G'];p=t['P'];c=t['C']
    d=v-u;h=np.abs(d)
    e=np.eye(8,dtype='f')[np.minimum(7,h)]
    k1=np.eye(4,dtype='f')[np.digitize(h,[2,4,9])]
    sig=np.sign(d).astype('f')[:,None]
    def local(a,sign):
        q=np.zeros((len(a),49),'f');i=a+sign
        keep=(i>=0)&(i<len(g))
        keep[keep]=t['s'][i[keep]]==t['s'][a[keep]]
        q[keep]=g[i[keep]]
        return q
    l,r=local(v,-1),local(v,1)
    features=[e,g[v],l+r,(g[v,:,None]*k1[:,None,:]).reshape(len(h),-1)]
    if k!='sym':
        features.extend([sig*e,sig*g[v],l-r])
    if k!='grammar':
        features.extend([p[v],c[v],(c[u]*c[v]).sum(1)[:,None],(p[u]*p[v]).sum(1)[:,None]])
    return np.column_stack(features)

def solve(build,n,y,guard,lam=5):
    # Normal equations in bounded blocks. Each entry contributes once.
    A=D=None
    for j in range(0,n,3072):
        guard()
        ix=slice(j,j+3072);x=build(ix)
        x=np.column_stack([x,np.ones(len(x))])
        if A is None:
            A=np.eye(x.shape[1])*lam;A[-1,-1]=0
            D=np.zeros((len(A),y.shape[1]))
        A+=x.T@x;D+=x.T@y[ix]
    guard()
    w=np.linalg.solve(A,D)
    assert np.isfinite(w).all() and np.linalg.norm(A@w-D)<1.e-6
    return w.astype('f')

def predict(t,W,k,guard,flip=False):
    m=W[k+'_center'];A=arms(t,k)
    # Sign intervention: leave each site's predicted tag and fuzzy values fixed.
    if flip:A[:,98:147]*=-1
    h=(A@m[:-1]+m[-1]).reshape(-1)
    allowed=np.where(h>=W[k+'_cut'])[0]
    ix,u,v=pairs(t,allowed)
    score=np.empty((len(u),2),'f')
    w=W[k+'_arc']
    for j in range(0,len(u),4096):
        guard()
        sel=slice(j,j+4096);x=edge(t,u[sel],v[sel],k)
        if flip:x[:,302:408]*=-1
        score[sel]=x@w[:-1]+w[-1]
    out=[];bounds=np.r_[0,np.diff(t['o'])[t['s'][allowed]].cumsum()]
    for j,c in enumerate(allowed):
        a,b=bounds[j:j+2];sites=v[a:b]
        if len(sites)<3:continue
        pred=score[a:b].copy();pred[sites==c]=-1.e8
        left=np.argsort(-pred[:,0])[:2]
        right=np.argsort(-pred[:,1])[:2]
        _,i,k2=max((pred[i,0]+pred[jj,1],i,jj) for i in left for jj in right if i!=jj)
        out.append([t['s'][c],sites[i],c,sites[k2]])
    return np.array(out,'i').reshape(-1,4),h

def language(t):
    return np.column_stack([t['P'],.65*t['G'],.25*t['C']])
