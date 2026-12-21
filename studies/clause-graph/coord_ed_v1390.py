"""Encode coordinated event sequences as edges on event nodes.
No copying of words, offsets, source length or source identifiers in this interface."""
import numpy as np
from pool_ed_v1139 import family
from components_ed_v1096 import unit
def backup(P,ix,lines,t,g,load,read,guard):
    words=family(lines,t,g,guard)
    m={w:i for i,w in enumerate(read(1140,'keys'))}
    Q=load(1140,'pool')['P']
    P=P.copy()
    for j,k in enumerate(ix):
        if not P[j].any() and words[k] in m:P[j]=Q[m[words[k]]]
    return unit(P)
def coordinate(lines,t,g,bank,index,info,a,load,read,guard):
    from grammar_ed_v1187 import encode
    from event_ed_v1115 import states
    cuts=info['cut'];rows=info['rows'];ix=cuts[:-1]
    cc=np.flatnonzero((np.diff(cuts)==1)&(t[ix]==g['tags'].index('CC')))
    group={}
    for j,h in enumerate(a['h']):group.setdefault(h[0],[]).append(j)
    seen=[];links=[]
    for k in cc:
        if k==0 or k+1==len(rows)or rows[k-1]!=rows[k+1]:continue
        u=group.get(k-1,[]);v=group.get(k+1,[])
        if len(u)==len(v)==1:
            seen.append(ix[k]);links.append([u[0],v[0]])
    seen=np.array(seen,dtype='i')
    q=encode(lines,g,bank,index,guard,t)
    P=states(q,bank['D'],guard)['P'][seen]
    V=backup(P,seen,lines,t,g,load,read,guard)
    return dict(nodes=np.asarray(links,dtype='i').reshape(-1,2),V=V)
