"""V620. Local ambiguity veto and clause-local mood, operating only on predicted graphs."""
from collections import Counter
from text_ed_v598 import norm,split
from graph_ed_v604 import TYPES
from quantified_ed_v618 import revise
from partitive_ed_v608 import order

def stem(v):
    return {'tells':'tell','told':'tell','telling':'tell'}.get(v,v)

def objects(train):
    count=Counter()
    for line in train:
        words=list(map(norm,split(line['x'])))
        for k,(h,r)in enumerate(line['arcs']):
            if h and TYPES[r]=='obj' and line['tag'][h-1][0]==6:
                count[stem(words[h-1]),words[k]]+=1
    return count

def label(node):return TYPES[node[0]]
def walk(n):
    if n:
        yield n
        for c in n[3]:yield from walk(c)

def ambiguous(graph,frames):
    # If the proposed embedded object is also a documented matrix object and
    # no evidence supports the new object's lower attachment, abstain.
    for n in walk(graph):
        for k in n[3]:
            if label(k)!='ccomp':continue
            for g in k[3]:
                if label(g)=='obj' and frames[stem(n[2]),g[2]] and not frames[stem(k[2]),g[2]]:
                    return True
    return False
def detach_temporals(g):
    # Move a marked temporal adverbial before the matrix clause if it governs a finite subject.
    # Only on statements with an explicit content clause. Never see the source or source order.
    if not g or not any(label(k)=='ccomp'for k in g[3]):return [],g
    variants=[]
    for k in g[3]:
        if label(k)!='advcl' or not any(label(y)=='nsubj'for y in k[3]):continue
        marks=[t for t in k[3]if label(t)in ('advmod','mark') and t[2] in ('when','before','after','once','until','while') and not t[3]]
        if len(marks)==1:variants.append((k,marks[0]))
    if len(variants)!=1:return [],g
    k,tag=variants[0]
    return [tag[2],(*k[:3],tuple(t for t in k[3] if t is not tag))],(*g[:3],tuple(t for t in g[3] if t is not k))

def clause_words(g,q,grammar):
    if not g:return []
    if q:
        # Keep the existing matrix question. A that-complement has declarative mood.
        out=order(grammar,True,g)
        for k in g[3]:
            if label(k)!='ccomp' or not any(label(t)=='mark'and t[2]=='that'for t in k[3]):continue
            src=[w for v in walk(k)for w in [v[2]]]
            ix=[i for i in range(len(out)-len(src)+1)if Counter(out[i:i+len(src)])==Counter(src)]
            if len(ix)==1:
                out[ix[0]:ix[0]+len(src)]=order(grammar,False,k)
        return out
    temp,root=detach_temporals(g)
    before=([temp[0]]+order(grammar,False,temp[1]))if temp else []
    return before+order(grammar,False,root)

def revise_mood(g,q,grammar,table,frames):
    n,edits=revise(g,table)
    if edits and ambiguous(n,frames):
        n,_=revise(g,{})
        edits=dict(veto=1)
    out=clause_words(n,q,grammar)
    assert Counter(out)==Counter(k[2]for k in walk(g))
    return dict(graph=n,words=out,question=q,phrase=' '.join(out).replace(" n't","n't").replace(" '","'"),changes=edits)
