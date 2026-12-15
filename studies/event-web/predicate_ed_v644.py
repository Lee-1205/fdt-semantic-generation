"""V644. Per-predicate consistency test. No source text or linear position."""
from graph_ed_v604 import TYPES
from collections import Counter
def conflicts(other):
    return any(k in ('obj','iobj','ccomp','csubj','xcomp') for k in other)
def target(labels,postags):
    ids=[i for i,(k,p) in enumerate(zip(labels,postags)) if k=='iobj'and p==2]
    if len(ids)!=1:return
    j=ids[0]
    if not conflicts(labels[:j]+labels[j+1:]):return j
def edit(g):
    if not g:return None
    t,p,v,ch=g
    sub=[edit(c)for c in ch]
    if p==6:
        j=target([TYPES[c[0]]for c in sub],[c[1]for c in sub])
        if j is not None:sub[j]=(TYPES.index('obj'),*sub[j][1:])
    return (t,p,v,tuple(sorted(sub)))
def transform(t):
    h=t['heads'];p=t['pos'];r=t['types'][:]
    for v,pos in enumerate(p,1):
        if pos!=6:continue
        ids=[i for i,u in enumerate(h)if u==v]
        j=target([TYPES[r[i]] for i in ids],[p[i]for i in ids])
        if j is not None:r[ids[j]]=TYPES.index('obj')
    return dict(t,types=r)
