"""Posthoc graph-only partitive attachment and value interventions. No text inputs to transform or D."""
from collections import Counter
from order_ed_v605 import ClauseOrder,normalize
from graph_ed_v604 import TYPES,Grammar
import re
def attach(node):
    r,p,v,kids=node
    children=[attach(x)for x in kids]
    if p==6:
        fractions=[z for z in children if TYPES[z[0]]=='obj' and re.fullmatch(r'\d+(?:\.\d+)?%',z[2])]
        partitives=[z for z in children if TYPES[z[0]]=='nmod' and any(TYPES[t[0]]=='case' and t[2]=='of'for t in z[3])]
        if len(fractions)==len(partitives)==1:
            f=fractions[0];x=partitives[0]
            children.remove(f);children.remove(x)
            children.append((*f[:3],tuple(sorted((*f[3],x)))))
    return r,p,v,tuple(sorted(children))
def ask_order(node,items):
    # frozen V606 question logic
    if not node:return items
    kids=node[3]
    sub=[c for c in kids if TYPES[c[0]] in ('nsubj','nsubj:pass')]
    aux=[c for c in kids if TYPES[c[0]] in ('aux','aux:pass','cop') and c[2] not in ('been','being','have','be','to')]
    if len(sub)==1 and len(aux)==1 and sub[0][2] not in ('who','what','which') and not sub[0][3]:
        s=sub[0][2];a=aux[0][2]
        if items.count(s)==items.count(a)==1 and items.index(s)<items.index(a):
            items=list(items);items.remove(a);items.insert(items.index(s),a)
    return items
def order(grammar,q,n):
    if not n:return []
    if q:return ask_order(n,Grammar.realize(grammar,(q,n)))
    return grammar.realize((q,n))
def fix(grammar,row):
    n=row['graph'];q=row['question']
    prev=order(grammar,q,n)
    assert prev==row['words']
    adjusted=attach(n)if n else None
    words=order(grammar,q,adjusted)
    assert Counter(words)==Counter(prev)
    return dict(question=q,graph=adjusted,words=words,changed=words!=prev,phrase=' '.join(words).replace(" n't","n't").replace(" '","'"))
def experiment(grammar,rows):
    result=[]
    for row in rows:
        result.append(fix(grammar,row))
    return result
def rotate_subject(node):
    # Swap two argument realizations in place, not the relation edges.
    r,p,v,c=node
    xs=[n for n in c if TYPES[n[0]]=='nsubj']
    ys=[n for n in c if TYPES[n[0]]=='obl' and any(k[2]=='to'and TYPES[k[0]]=='case'for k in n[3])]
    if len(xs)!=1 or len(ys)!=1 or xs[0][3] or len(ys[0][3])!=1:return
    a,b=xs[0],ys[0]
    if a[2]==b[2]or '?'in (a[2],b[2]):return
    return r,p,v,tuple(sorted((z[0],b[1],b[2],z[3])if z==a else (z[0],a[1],a[2],z[3])if z==b else z for z in c))
def swap_clause(node,other):
    r,p,v,c=node
    xs=[n for n in c if TYPES[n[0]]=='ccomp']
    ys=[n for n in other[3] if TYPES[n[0]]=='ccomp']
    if len(xs)!=1 or len(ys)!=1:return
    return r,p,v,tuple(sorted(ys[0] if z==xs[0]else z for z in c))
