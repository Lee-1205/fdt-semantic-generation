"""V647. Research prototype for scope-aware ordering of a decoded event graph.
A scope signal can override a prior only for a local, recognized operator group.
All inputs are produced upstream. No source text, sentence ID, permutation or reference.
"""
from collections import Counter
from graph_ed_v604 import TYPES
from focus_ed_v642 import apply
from predicate_ed_v644 import edit
from partitive_ed_v608 import order
from relative_ed_v624 import front_relative

def render(grammar,q,g,op,repair_role=False):
    if repair_role:g=edit(g)
    candidate=order(grammar,q,g)
    selected=candidate
    licensed=False
    if op and not q and g:
        # Do not use a satellite modifier with an overt subject between it and the auxiliary.
        # Require a single bare actor and a local post-subject operator group.
        actor=[c[2] for c in g[3] if TYPES[c[0]]=='nsubj' and not c[3]]
        if len(actor)==1 and candidate.count(actor[0])==1:
            mode=grammar.mode
            try:
                grammar.mode='off'
                src=order(grammar,q,g)
            finally:
                grammar.mode=mode
            a=dict(graph=g,question=q,words=src)
            left=apply(a,1);right=apply(a,2)
            if left!=right:
                where=next(i for i in range(len(src)) if left[i]!=right[i])
                if where and src[where-1]==actor[0]:
                    licensed=True
                    selected=left if op==1 else right
    assert Counter(selected)==Counter(candidate)
    return front_relative(g,selected),licensed
