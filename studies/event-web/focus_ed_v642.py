"""Bounded operator scope hypothesis. One ternary relation at root, absent on ambiguity."""
from graph_ed_v604 import TYPES
from collections import Counter
def classify(t):
    edges=t['heads'];labels=[TYPES[k]for k in t['types']]
    if not edges:return 0
    head=edges.index(0)+1
    if t['pos'][head-1]!=6:return 0
    def get(r):
        ix=[j for j,(h,k)in enumerate(zip(edges,labels),1)if h==head and k==r]
        return ix[0] if len(ix)==1 and ix[0]not in edges else 0
    aux,neg,mod=(get(r)for r in ('aux','neg','advmod'))
    if not min(aux,neg,mod):return 0
    if t['pos'][mod-1]!=4:return 0
    if aux<neg<mod<head:return 1
    if mod<aux<neg<head:return 2
    return 0

def apply(row,op):
    words=list(row['words'])
    if not op or row['question']:return words
    def find(r):
        cs=[c for c in row['graph'][3]if TYPES[c[0]]==r]
        if len(cs)==1 and not cs[0][3] and words.count(cs[0][2])==1:return cs[0][2]
    aux,neg,mod=(find(r)for r in ('aux','neg','advmod'))
    if not all([aux,neg,mod])or neg!='not' or mod=='?' or len({aux,neg,mod})!=3:return words
    slots=[i for i,w in enumerate(words)if w in (aux,neg,mod)]
    if slots[-1]-slots[0]!=2:return words
    alt=[aux,neg,mod] if op==1 else [mod,aux,neg]
    for i,u in zip(slots,alt):words[i]=u
    assert Counter(words)==Counter(row['words'])
    return words
