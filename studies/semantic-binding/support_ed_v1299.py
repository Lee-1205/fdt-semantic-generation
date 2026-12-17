"""Adjudicate clause-initial phrases using their predicted parent.
Only the predicted parse is consulted here, before serialization for D.
Keep post-object and relative support distinct from the fronted adjunct.
"""
import numpy as np
def select(a,q,labels):
    s,_,v,t=a['h'].T
    p,_,h=a['adj'].T
    present=q['strict']&(p>=0)
    front=present&(p<v)
    relative=present&(p>t+1)
    kinds=np.asarray(labels)[a['rel']]
    conn=(a['parent'][h]+a['o'][s]==v)&(a['parent'][p]+a['o'][s]==h)
    extended=(front & conn & (kinds[h]=='obl')) | relative
    ordinary=present&(p==t+1)
    assert np.array_equal(present,ordinary|front|relative)
    return dict(post=ordinary,accept=extended|ordinary,front=front,relative=relative)
