"""Tree-to-text linearization using unlabeled order at runtime.
Learn local direction preferences on TRAIN. No source strings, indices or external language model at prediction.
"""
from collections import Counter,defaultdict
from math import log
from text_ed_v598 import norm,split

def descriptor(r,p,word,size,marks):
    # One extra descriptor for a decoded adverbial. No phrases, actor names or adjacent strings.
    cue=word if r in (6,7,8,9,13,14,24,25,32) else ''
    return (r,p,min(3,0 if size<=1 else 1 if size<=3 else 2 if size<=7 else 3),cue,marks,word if r==10 else "")

def keys(parent,role,q,a,b):
    yield (a[0],b[0])
    yield (parent,a[0],b[0])
    yield (parent,q,a[:2],b[:2])
    yield (parent,q,a[:3],b[:3])
    yield (parent,q,role,a[:3],b[:3])
    if a[3] or b[3] or a[4] or b[4]:yield (parent,q,a[:5],b[:5])
    # Shrink lexical direction counts toward the syntactic distribution.
    if a[5] or b[5]:
        yield ('adv',a[0],a[5],b[0],b[5])
        yield ('adv-head',parent,a[0],a[5],b[0],b[5])
        yield ('adv-size',parent,q,a[:3],a[5],b[:3],b[5])

class Realizer:
    def __init__(self,counts=None):
        self.counts=counts if counts is not None else Counter()
    def observe(self,row):
        tags=row['tag'];arc=row['arcs']
        terms=list(map(norm,split(row['x'])))
        assert len(arc)==len(terms)==len(tags)
        q=bool(row['bits'][2])
        kids=defaultdict(list)
        good={j for j,t in enumerate(terms,1)if any(c.isalnum()for c in t)}
        for j in sorted(good):
            h,r=arc[j-1]
            if h in good and h!=j and 0<=r<45 and tags[j-1][0]>0:kids[h].append(j)
        sizes={}
        def count(h,path):
            if h in path:raise ValueError('cycle in TRAIN')
            if h not in sizes:sizes[h]=1+sum(count(j,path|{h})for j in kids.get(h,()))
            return sizes[h]
        for h,x in kids.items():
            p=tags[h-1][0];role=arc[h-1][1]
            if p<=0:continue
            group=[(h,descriptor(-1,p,'',1,()))]
            for j in x:
                marks=tuple(sorted(terms[z-1]for z in kids.get(j,())if arc[z-1][1]in (13,24,25)))
                group.append((j,descriptor(arc[j-1][1],tags[j-1][0],terms[j-1],count(j,set()),marks)))
            group.sort()
            for i,(_,a) in enumerate(group):
                for _,b in group[i+1:]:
                    self.counts.update(keys(p,role,q,a,b))
    def pair(self,p,r,q,a,b):
        left_prob=right_prob=.5
        weights=(1,6,12,20,32)+((24,) if a[3] or b[3] or a[4] or b[4] else ())+((6,10,16) if a[5] or b[5] else ())
        for u,v,k in zip(keys(p,r,q,a,b),keys(p,r,q,b,a),weights,strict=True):
            left=self.counts[u];right=self.counts[v]
            left_prob=(left+k*left_prob)/(left+right+k)
            right_prob=(right+k*right_prob)/(left+right+k)
        return log(left_prob)-log(right_prob)
    def realize(self,packet):
        q,root=packet
        if not root:return []
        def walk(node):
            r,p,w,kids=node
            group=[(descriptor(-1,p,'',1,()),[w])]
            for c in sorted(kids):
                content=walk(c)
                marks=tuple(sorted(x[2]for x in c[3]if x[0]in (13,24,25)))
                group.append((descriptor(*c[:3],len(content),marks),content))
            if len(group)==1:return [w]
            # Insert the next subtree where its conditional pair log odds are maximized.
            # One deterministic removal and insertion sweep reduces order sensitivity.
            mat=[[self.pair(p,r,q,a,b) if i!=j else 0. for j,(b,_)in enumerate(group)]for i,(a,_)in enumerate(group)]
            order=[]
            for i in list(range(len(group)))*2:
                if i in order:order.remove(i)
                cost=best=idx=0
                for j,n in enumerate(order,1):
                    cost+=mat[i][n]
                    if cost<best:best=cost;idx=j
                order.insert(idx,i)
            return [word for i in order for word in group[i][1]]
        return walk(root)
