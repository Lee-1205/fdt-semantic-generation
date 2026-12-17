"""Explicit comparison of ordinary and fronted subject-object orders, learned from train only."""
import numpy as np
from event_ed_v1115 import arms,edge,pairs,language,solve,states

def center_features(t):
    a=arms(t,'signed')
    # Reusable tag conjunctions across a candidate. No named words, lexical IDs or labels at inference.
    n=len(a);ix=np.arange(n);o=t['o'];s=t['s']
    g=t['G'].argmax(1).astype('i')
    V=np.empty((n,4),'i')
    for j,sign in enumerate([-1,-2,1,2]):
        h=ix+sign
        m=(h>=o[s])&(h<o[s+1])
        V[:,j]=np.where(m,g[h.clip(0,n-1)],49)
    # Hash tag pairs into a fixed signed feature space, no output templates.
    bank=np.zeros((n,256),'f')
    for j,(l,r) in enumerate(((0,2),(1,0),(2,3))):
        val=V[:,l]*50+V[:,r]+2500*j
        hashing=val.astype('int64')*2654435761
        bank[ix,(hashing>>16)&255]+=np.where((hashing>>24)&1,-.5,.5)
    return np.column_stack([a,bank])

def route(t,W,guard):
    A=center_features(t)
    ix=np.flatnonzero(t['G']@W['eligible']>0)
    scores=A[ix]@W['centers'][:-1]+W['centers'][-1]
    base=arms(t,'signed')
    initial=base@W['original'][:-1]+W['original'][-1]
    centers=np.flatnonzero(initial.ravel()>=W['threshold'])
    picked=ix[scores.sum(1)>=W['cut']]
    union=np.union1d(centers,picked)
    groups,u,v=pairs(t,union)
    arc=np.empty((len(u),2),'f')
    for j in range(0,len(u),4096):
        guard();sl=slice(j,j+4096)
        features=edge(t,u[sl],v[sl],'signed')
        arc[sl]=features@W['arcs'][:-1]+W['arcs'][-1]
    modes=np.zeros(len(A),bool)
    modes[ix]=scores[:,1]>scores[:,0]
    out={k:[]for k in ('center','edge','combined')}
    front=np.zeros(len(u),'f')
    sub=np.where(modes[u])[0]
    if len(sub):
        front[sub]=(edge(t,u[sub],v[sub],'signed')@W['front'][:-1]+W['front'][-1]).reshape(-1)
    old=set(centers);new=set(picked)
    bounds=np.r_[0,np.diff(t['o'])[t['s'][union]].cumsum()]
    for j,c in enumerate(union):
        l,r=bounds[j:j+2];sites=v[l:r]
        if len(sites)<3:continue
        for k in out:
            if c not in (old if k=='edge'else new):continue
            y=arc[l:r].copy()
            if k!='center'and modes[c]:y[:,1]=front[l:r]
            y[sites==c]=-1.e8
            left=np.argsort(-y[:,0])[:2];right=np.argsort(-y[:,1])[:2]
            _,i,h=max((y[i,0]+y[b,1],i,b) for i in left for b in right if i!=b)
            out[k].append([t['s'][c],sites[i],c,sites[h]])
    return {k:np.asarray(v,'i') for k,v in out.items()},modes
