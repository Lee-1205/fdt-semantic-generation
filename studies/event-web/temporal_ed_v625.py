"""Generate a second analysis for a single temporal adjunct on a relative clause.
This is an ambiguity diagnostic. No target-dependent selection."""
from collections import Counter
from mood_ed_v620 import label,walk,clause_words
from relative_ed_v624 import front_relative
from quantified_ed_v618 import cast
from order_ed_v605 import normalize

def alternative(graph,question,grammar):
    if not graph or question: return None
    root=normalize(graph)
    if any(label(x) in ('obl:unmarked','advmod','obl') for x in root[3]):return None
    if sum(label(x)=='obj' for x in root[3])!=1:return None
    candidates=[]
    for person in root[3]:
        if label(person)!='iobj':continue
        for rel in person[3]:
            if label(rel)!='acl:relcl':continue
            if not any(label(k)=='obj' and k[2] in ('that','whom','which') for k in rel[3]):continue
            for t in rel[3]:
                if label(t) in ('obl:unmarked','advmod','obl') and not t[3] and t[2] in ('today','tomorrow','yesterday','tonight'):
                    candidates.append((person,rel,t))
    if len(candidates)!=1:return None
    person,rel,t=candidates[0]
    new_rel=cast(rel,label(rel),[k for k in rel[3] if k is not t])
    new_rec=cast(person,label(person),[new_rel if k is rel else k for k in person[3]])
    n=cast(root,label(root),[new_rec if k is person else k for k in root[3]]+[t])
    words=front_relative(n,clause_words(n,False,grammar))
    assert Counter(words)==Counter(k[2] for k in walk(root))
    return dict(graph=n,question=False,words=words,phrase=' '.join(words).replace(" n't","n't").replace(" '","'"))
