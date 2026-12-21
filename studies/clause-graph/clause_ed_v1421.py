"""A train-only complement classifier. No gold arcs in the design matrix."""
import numpy as np
def design(U,tags,guard):
    P,C,G,s=map(U.get,['P','C','G','s'])
    t=np.asarray(tags)[G.argmax(1)]
    k=np.flatnonzero(np.isin(t,['IN','WRB','WDT']) & np.isin(np.roll(t,1),['VBD','VBP','VBZ','VBN','VB','VBG']) & (s==np.roll(s,1)))
    assert k[0]>0
    F=[np.ones((len(k),1),'f'),P[k],P[k-1],C[k],C[k-1]]
    for step in (-2,-1,0,1,2,3,4):
        ix=np.clip(k+step,0,len(t)-1)
        F.append(G[ix]*(s[ix]==s[k])[:,None])
    guard()
    return k,np.column_stack(F)
