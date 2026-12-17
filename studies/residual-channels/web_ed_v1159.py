"""English inputs -> fuzzy channels plus predicted grammatical form. No gold roles."""
import numpy as np
from combine_ed_v1097 import packet,compose
from morph_ed_v1094 import Analyzer
def encode(lines,grammar,q,index,guard):
    o=np.r_[0,np.cumsum(list(map(len,lines)))]
    roots=[];tags=[]
    an=Analyzer(grammar)
    for j,line in enumerate(lines):
        if not j%128:guard()
        for lemma,pos in an.parse(line):
            roots.append(index.get(lemma,-1));tags.append(an.tags.index(pos))
    family=np.array(roots,'i')
    ctx=packet(q,family,o,guard)
    z=dict(o=o,g=np.array(tags,'i1'))
    for k in ('p','c'):
        z[k]=np.empty((len(roots),24),'i2');z[k+'w']=np.empty((len(roots),24),'f2')
    for i in range(0,len(roots),1024):
        guard()
        u=slice(i,i+1024);size=len(ctx[u])
        # Stabilize GEMM row blocking by padding the last partial tile only.
        pk=np.zeros((1024,96),'f');pk[:size]=ctx[u]
        pf=np.full(1024,-1,'i');pf[:size]=family[u]
        px,cx,_=compose(q,pf,pk);P,C=px[:size],cx[:size]
        for k,a in [('p',P),('c',C)]:
            ix=np.argpartition(-a,23,axis=1)[:,:24]
            ix.sort(axis=1)
            mass=np.take_along_axis(a,ix,axis=1)
            z[k][u]=np.where(mass>0,ix,0)
            z[k+'w'][u]=mass
    return z

