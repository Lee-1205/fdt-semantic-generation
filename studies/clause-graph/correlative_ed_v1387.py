"""Clause routing. Only E sees inputs. D gets numeric event edges and the fuzzy linker only."""
import numpy as np
from connective_ed_v1369 import route
from grammar_ed_v1187 import encode
from lexical_ed_v1166 import boundaries

def split(lines,o,g,bank,index,t,fit,guard,floor):
    q=encode(lines,g,bank,index,guard,t)
    ix,z,P=route(q,bank['D'],fit,g['tags'],guard)
    # The existing coordination mechanism decides whether the candidate has
    # local finite nuclei. Do not convert a lexical marker in the decoder.
    from local_ed_v1374 import frame
    confident=frame(ix,t,o,g['tags'])
    z=np.where(confident,np.maximum(z,floor),z)
    # Repeated component around a third term is a possible correlative.
    # Splitting directly at either end would maroon a lexical operator.
    q=np.flatnonzero(np.diff(ix)==2)
    ids=np.repeat(np.arange(len(o)-1),np.diff(o))
    q=q[ids[ix[q]]==ids[ix[q+1]]]
    if len(q):
        same=(P[q]*P[q+1]).sum(1)>.995
        z[q[same]]=z[q[same]+1]=-99.
    flag=t.copy()
    flag[ix[z>0]]=g['tags'].index('CC')
    cut,rows=boundaries(flag,o,g)
    single=cut[:-1][np.diff(cut)==1]
    used=(z>0)&np.isin(ix,single)
    active=np.flatnonzero(used)
    idx=np.searchsorted(cut,ix[active])
    ok=(idx>0)&(idx+1<len(rows))
    if len(idx):
        ok&=(rows[np.maximum(idx-1,0)]==rows[idx])&(rows[np.minimum(idx+1,len(rows)-1)]==rows[idx])
    active=active[ok];idx=idx[ok]
    assert np.array_equal(cut[idx],ix[active])
    chunk=[lines[n][l-o[n]:r-o[n]]for l,r,n in zip(cut,cut[1:],rows)]
    assert [x for row in lines for x in row]==[x for row in chunk for x in row]
    return chunk,dict(ix=ix,logit=z,cut=cut,rows=rows,active=active,idx=idx,o=o),P[active]
def link(info,a,V):
    # Abstention if one side is ambiguous. No absolute offsets in the graph.
    group={}
    for i,h in enumerate(a['h']):group.setdefault(h[0],[]).append(i)
    left=[];right=[];items=[]
    for b,k in enumerate(info['idx']):
        L=group.get(k-1,[]);R=group.get(k+1,[])
        if len(L)==len(R)==1:
            left.append(L[0]);right.append(R[0]);items.append(b)
    edge=np.column_stack([left,right]).astype('i')
    return dict(nodes=edge,V=V[items]),np.array(items,'i')
