"""Canonical order for paired directional currency complements. No amounts are constructed."""
from collections import Counter
from graph_ed_v604 import TYPES
import re

def directional(graph,words):
    if not graph or graph[1]!=6:return words
    pairs={}
    for rel,tag,v,kids in graph[3]:
        if len(kids)!=1 or not re.fullmatch(r"[$£€]\d[\d,.]*",v):continue
        link=kids[0]
        if TYPES[link[0]]!='case' or link[2] not in ('from','to') or link[3]:continue
        k=link[2]
        if k in pairs:return words
        pairs[k]=v
    if set(pairs)!={'from','to'}:return words
    a,b=pairs['from'],pairs['to']
    if a[0]!=b[0] or a==b or any(words.count(t)!=1 for t in ('from','to',a,b)):return words
    j=words.index('to')
    if words[j:j+4]!=['to',b,'from',a]:return words
    result=words[:j]+words[j+2:j+4]+words[j:j+2]+words[j+4:]
    assert Counter(result)==Counter(words)
    return result

def test():
    def amount(unit,v,w):
        return [35,10,unit+v,[[13,8,w,[]]]]
    def root(kids):return [0,6,'move',kids]
    counter=0
    for sign in '$£€':
        for a,b in [('2','3'),('500','2'),('8.25','13.59')]:
            for l,r in [(a,b),(b,a)]:
                x,y=sign+l,sign+r
                p=amount(sign,l,'from');q=amount(sign,r,'to')
                normal=['move','from',x,'to',y]
                reversed_words=['move','to',y,'from',x]
                for kids in ([p,q],[q,p]):
                    assert directional(root(kids),normal)==normal
                    assert directional(root(kids),reversed_words)==normal
                    assert directional(root(kids+[q]),reversed_words)==reversed_words
                    assert directional(root(kids),reversed_words+['to'])==reversed_words+['to']
                    counter+=4
    return counter
if __name__=='__main__':print(test())
