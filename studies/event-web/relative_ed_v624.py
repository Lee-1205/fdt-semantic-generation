"""Experimental linearization for uniquely bounded relative object pronouns.
No label, new token, deletion, target length or graph mutation.
"""
from collections import Counter
from mood_ed_v620 import label,walk

def front_relative(graph,words):
    out=list(words)
    for c in walk(graph):
        if label(c)!='acl:relcl' or c[1]!=6:continue
        obj=[n for n in c[3] if label(n)=='obj']
        if len(obj)!=1 or obj[0][3] or obj[0][2] not in ('that','whom','which'):continue
        if not any(label(n)=='nsubj' for n in c[3]):continue
        token=obj[0][2]
        bag=Counter(n[2] for n in walk(c))
        if bag[token]!=1:continue
        width=sum(bag.values())
        at=[i for i in range(len(out)-width+1) if Counter(out[i:i+width])==bag]
        if len(at)!=1:continue
        i=at[0]
        out.insert(i,out.pop(out.index(token,i,i+width)))
    assert Counter(out)==Counter(words)
    return out

def test():
    from graph_ed_v604 import TYPES
    def n(rel,p,w,*kids):return TYPES.index(rel),p,w,kids
    sub=n('nsubj',2,'june')
    def rel(t):return n('acl:relcl',6,'met',sub,n('obj',5,t))
    for w in ('whom','which','that'):
        phrase=['the','one','june','met',w,'left']
        out=front_relative(rel(w),phrase)
        assert out==['the','one',w,'june','met','left']
        assert front_relative(rel(w),out)==out
        assert front_relative(rel(w),phrase*2)==phrase*2
        assert front_relative(n('ccomp',6,'met',sub,n('obj',5,w)),phrase)==phrase
    assert front_relative(rel('sam'),['june','met','sam'])==['june','met','sam']
    assert front_relative(None,[])==[]
    return 14
