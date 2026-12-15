"""Exact diagnostic on a fixed unordered graph. No model or dataset access."""
from collections import Counter
from functools import lru_cache
from itertools import product,permutations
from graph_ed_v604 import TYPES
from text_ed_v598 import split,norm
from partitive_ed_v608 import ask_order

def lex(s):
    return tuple(norm(w) for w in split(s) if any(c.isalnum() for c in w))

def nodes(g):
    if g:
        yield g[2]
        for c in g[3]:
            yield from nodes(c)

def accepts(g, seq):
    """Can a projective linearizer emit seq? Each child is one contiguous block."""
    def visit(node):
        blocks=[leaf(lex(node[2]))]+[visit(c) for c in node[3]]
        widths=[u for u,_ in blocks]
        total=sum(widths)
        @lru_cache(None)
        def ok(start,mask):
            if not mask:return True
            for i,(w,check) in enumerate(blocks):
                if mask & (1<<i) and check(start) and ok(start+w,mask^(1<<i)):
                    return True
            return False
        def matches(start):
            return start>=0 and start+total<=len(seq) and ok(start,(1<<len(blocks))-1)
        return total,matches
    def leaf(tokens):
        return len(tokens),lambda s:seq[s:s+len(tokens)]==tokens
    n,root=visit(g)
    return n==len(seq) and root(0)

def possible(g, seq, q):
    # All q panels with a matching multiset must have single-lexeme nodes here.
    # For auxiliary movement, enumerate preimages of the actual question rule.
    if not q:return accepts(g,seq)
    assert all(lex(v)==(v,) for v in nodes(g))
    for i in range(len(seq)):
        r=seq[:i]+seq[i+1:]
        for j in range(len(seq)):
            candidate=r[:j]+(seq[i],)+r[j:]
            if tuple(ask_order(g,list(candidate)))==seq and accepts(g,candidate):return True
    return False

def classify(x,row):
    expected=lex(x)
    g=row['graph']
    emitted=lex(row['phrase'])
    assert Counter(nodes(g))==Counter(row['words'])
    assert emitted==tuple(w for t in row['words'] for w in lex(t))
    assert row['question']==('?' in x)
    if not expected:return 'empty'
    if '?' in row['words']:return 'unread'
    if Counter(expected)!=Counter(emitted):return 'different'
    assert g and possible(g,emitted,row['question'])
    if expected==emitted:return 'hit'
    if possible(g,expected,row['question']):return 'order'
    return 'structure'

def test():
    # Independent factorial enumeration for repeated tokens and nested constituents.
    def enumerate_words(t):
        children=[list(enumerate_words(c)) for c in t[3]]
        for v in product([lex(t[2])],*children):
            for p in permutations(v):
                yield sum(p,())
    def leaf(r,w,*kids):return (TYPES.index(r),1,w,kids)
    n=0
    for g in (leaf('root','likes',leaf('nsubj','sam'),leaf('obj','sam',leaf('amod','young'))),
              leaf('root','buy',leaf('nsubj','mary'),leaf('aux','did'),leaf('obj','cards',leaf('amod','red'))),
              leaf('root','paid',leaf('nsubj','rosa'),leaf('obj','$12.75'))):
        for q in (False,True):
            if q and any(lex(v)!=(v,) for v in nodes(g)):continue
            oracle={tuple(ask_order(g,list(z))) if q else z for z in enumerate_words(g)}
            for p in set(permutations(sum((lex(w) for w in nodes(g)),()))):
                assert possible(g,p,q)==(p in oracle)
                n+=1
    return n
if __name__=='__main__':
    print('PASS',test())
