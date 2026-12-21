"""Numerical event-pair reader, separate from the tree decoder.
Predict the location and orientation of a modifier, with an abstention class."""
import numpy as np
from collections import defaultdict
def propose(U,h,B,guard):
    P=U['P'];C=U['C'];G=U['G'];o=U['o']
    by=defaultdict(list)
    for j,(s,x,v,y)in enumerate(h):by[int(s)].append(j)
    scores=P@B.T;votes=np.flatnonzero(scores.max(1)>.992)
    candidates=[];temp=defaultdict(list)
    for site in votes:temp[U['s'][site]].append(site)
    for s,ls in by.items():
        if not s%128:guard()
        seq=sorted(ls,key=lambda i:h[i,2])
        for j in range(len(seq)-1):
            left,right=seq[j:j+2];l=h[left,2];r=h[right,2]
            if r==l:continue
            prev=h[seq[j-1],2] if j else o[s]-1
            for m in temp[s]:
                if prev<m<r and m!=l:
                    candidates.append([left,right,m])
    if not candidates:return np.zeros((0,3),'i'),None,None
    y=np.asarray(candidates,'i')
    a,b,t=y.T;s,h0,v0,u0=h[a].T;_,h1,v1,u1=h[b].T
    L=t<v0
    def scal(d):return np.stack([np.clip(d/10,-1,1),d<0,d==0,d==1,d==2,abs(d)<4,abs(d)>8],1)
    def tag(d):
        j=t+d;ok=(j>=o[s])&(j<o[s+1])
        return G[np.where(ok,j,t)]*ok[:,None]
    def region(lo,hi):
        counts=np.cumsum(np.vstack([np.zeros(G.shape[1]),G]),0)
        return np.minimum((counts[hi]-counts[lo]).clip(0,3),2)
    F=[np.ones((len(t),1)),scores[t],G[t],G[v0],G[v1],G[h0],G[h1],tag(-1),tag(1),tag(2),tag(3)]
    F += [region(np.minimum(v0,t)+1,np.maximum(v0,t)),region(np.maximum(v0,t)+1,v1)]
    F += [scal(x)for x in [t-o[s],t-h0,t-v0,t-u0,t-h1,t-v1,t-u1,v1-v0]]
    F += [L[:,None]*scores[t],C[t],P[v0,:96]*P[v1,:96]*8]
    return y,np.column_stack(F).astype('f'),L
def fit(X,y,guard,tick):
    Z=X.astype('d');w=np.zeros(Z.shape[1],'d')
    reg=np.full(len(w),4.);reg[0]=.05;hist=[]
    for _ in range(9):
        tick(1,1)
        z=Z@w;p=1/(1+np.exp(-z))
        grad=Z.T@(p-y)+reg*w
        mat=Z.T@((p*(1-p))[:,None]*Z)+np.diag(reg)
        hist.append(float(np.logaddexp(0,z).sum()-z@y+.5*(reg*w)@w))
        w-=np.linalg.solve(mat,grad)
    assert hist[-1]<hist[0]and np.isfinite(w).all()
    return w,hist
