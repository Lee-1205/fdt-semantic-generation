"""Exploratory E-only PP attachment. No vocabulary or output targets. D sees only an unordered tree."""
from graph_ed_v604 import TYPES
from collections import Counter
def proposal(t,arc):
    ids=t['ids'];h=[-1]+t['heads'];r=['']+[TYPES[i]for i in t['types']];p=[0]+t['pos']
    def kids(i,labels=None):
        return [j for j in range(1,len(h))if h[j]==i and (labels is None or r[j]in labels)]
    def desc(i):
        yield i
        for j in kids(i):yield from desc(j)
    edits=[]
    for i in range(1,len(h)):
        v=h[i]
        if not (0<i<v and r[i]=='obl' and p[v]==6 and p[i] in (1,2) and kids(i,{'case'})):continue
        start=min(desc(i))
        subject=kids(v,{'nsubj','nsubj:pass'})
        if len(subject)!=1 or not any(max(desc(i))<a<v for a in kids(v,{'aux','aux:pass'})):continue
        s=subject[0]
        if max(desc(s))!=start-1:continue
        # A nominal with its own adposition directly inside a finite relative clause.
        # A following PP competes between this nominal, that relative predicate and the main verb.
        for verb in kids(s,{'acl:relcl'}):
            if p[verb]!=6:continue
            for z in kids(verb,{'obl'}):
                if p[z]not in (1,2) or not kids(z,{'case'})or max(desc(z))!=start-1:continue
                if not min(desc(z))>verb or not z<i:continue
                def value(k):return float(arc[ids[i-1]-1,ids[k-1]])
                if value(v)-value(z)>1.5 or value(verb)-value(z)>1.5:continue
                edits.append(dict(i=i,v=v,z=z,verb=verb,scores=[value(k)for k in (v,z,verb)]))
    return edits[0] if len(edits)==1 else None
def change(t,a,arm):
    if not a:return t
    ret=dict(t,heads=list(t['heads']),types=list(t['types']))
    ret['heads'][a['i']-1]=a['verb' if arm=='relative' else 'z']
    if arm=='nominal':ret['types'][a['i']-1]=TYPES.index('nmod')
    return ret
def transport(g,t,a,arm):
    # Only for replaying saved trees. Resolve endpoints by subtree signature, never source words.
    if not a:return g
    def nodes(x):
        yield x
        for c in x[3]:yield from nodes(c)
    def shape(x):
        return (x[0],x[1],tuple(sorted(shape(c)for c in x[3])))
    def structure(t,i):
        return (t['types'][i-1],t['pos'][i-1],tuple(sorted(structure(t,j)for j,b in enumerate(t['heads'],1)if b==i)))
    if structure(t,t['heads'].index(0)+1)!=shape(g):return
    def find(k):
        items=[x for x in nodes(g)if shape(x)==structure(t,a[k])]
        return items[0]if len(items)==1 else None
    left=find('i');right=find('verb' if arm=='relative'else 'z')
    if not left or not right:return
    rel=TYPES.index('nmod') if arm=='nominal' else left[0]
    def edit(x):
        children=[edit(v)for v in x[3]if v is not left]
        if x is right:children.append((rel,*left[1:]))
        return (*x[:3],tuple(sorted(children)))
    out=edit(g)
    assert Counter(x[2]for x in nodes(g))==Counter(x[2]for x in nodes(out))
    u=change(t,a,arm)
    assert shape(out)==structure(u,u['heads'].index(0)+1)
    return out
