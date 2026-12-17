"""Build anonymous event packets. Only grammar and role types determine layout.
Side is relative to the predicted governor for modifiers. Drop absolute offsets.
"""
import numpy as np
def types(rels):
    return [(-1,'sbj',0),(-1,'act',0),(-1,'obj',0)]+[(slot,key,side) for slot in range(3)
      for key in (('aux','advmod','obl:unmarked','compound:prt')if slot==1 else ('det','amod','nummod','compound','nmod:poss'))
      for side in (-1,1)]
def packets(h,o,parent,rel,classes):
    tags=types(classes);mk={k:i for i,k in enumerate(tags)}
    owner=np.repeat(np.arange(len(o)-1),np.diff(o));child={}
    for at,u in enumerate(parent):
        if u<0:continue
        to=o[owner[at]]+u
        assert owner[to]==owner[at]
        child.setdefault(to,[]).append(at)
    values=[];offset=[0]
    for row in h:
        event=list(enumerate(row[1:]))
        for slot,at in enumerate(row[1:]):
            for c in child.get(at,[]):
                if c in row[1:]:continue
                key=slot,classes[rel[c]],1 if c>at else -1
                if key in mk:event.append((mk[key],c))
        event.sort()
        values.extend(event);offset.append(len(values))
    a=np.asarray(values,'i').reshape(-1,2)
    return np.asarray(offset,'i'),a[:,0],a[:,1]
def fit_order(offset,kind,position,nt):
    above=np.ones((nt,nt),float)
    # Learn preferences between grammatical slots in ordinary declarative order.
    n=0
    for i,j in zip(offset,offset[1:]):
        k=kind[i:j];p=position[i:j]
        if not p[0]<p[1]<p[2]: continue
        n+=1
        for a,b in zip(*np.where(p[:,None]<p[None,:])):above[k[a],k[b]]+=1
    return above,n
def layout(kind,above):
    # Pairwise majority ranking. Same type ties use occurrence order.
    A=above[kind[:,None],kind[None,:]]
    z=(A/(A+A.T)).sum(1)
    return np.argsort(-z,kind='stable')
