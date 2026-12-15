"""V605. Train-only local ordering on unordered graphs. No sentence, source order or gold length at realization."""
from graph_ed_v604 import TYPES,Grammar
from collections import Counter,defaultdict
from text_ed_v598 import split,norm
import math
def normalize(node):
    r,p,w,c=node
    return r,p,w,tuple(sorted(normalize(v)for v in c))
def flag(node):
    r,p,w,c=node
    return (r,p,int(bool(c)),next((k[2] for k in c if TYPES[k[0]] in ('case','cc','mark')),None))
class ClauseOrder(Grammar):
    def __init__(self,train,guard):
        super().__init__(train)
        self.fine=Counter()
        for idx,row in enumerate(train):
            if not idx%256:guard()
            arcs=row['arcs'];pos=[a[0] for a in row['tag']]
            form=[norm(t)for t in split(row['x'])]
            children=defaultdict(list)
            for dep,(h,r) in enumerate(arcs,1):
                if h>0 and TYPES[r]!='punct':children[h].append(dep)
            def trainflag(j):
                r=arcs[j-1][1]
                return (r,pos[j-1],int(bool(children.get(j))),min((form[k-1]for k in children.get(j,()) if TYPES[arcs[k-1][1]]in ('case','cc','mark')),default=None))
            for j,group in children.items():
                p=pos[j-1];g=arcs[j-1][1]
                items=[(j,(-1,p,0,None))]+[(k,trainflag(k))for k in group]
                for m,a in items:
                    for n,b in items:
                        if m<n:self.fine.update(self.extra(p,g,a,b))
    @staticmethod
    def extra(p,g,a,b):
        return [(a[:3],b[:3]),(p,a[:3],b[:3]),(p,g,a[:2],b[:2]),(p,a,b)]
    def probability(self,p,g,q,a,b):
        s=self.before(p,q,a[:2],b[:2])
        for key,rev,k in zip(self.extra(p,g,a,b),self.extra(p,g,b,a),(120,48,24,12)):
            t=self.fine[key];u=self.fine[rev]
            s=(t+k*s)/(t+u+k)
        return max(.001,min(.999,s))
    def realize(self,packet,adjust=True):
        q,node=packet
        if node is None:return []
        def walk(u):
            g,p,word,kids=u
            bag=[((-1,p,0,None),[word])]+[(flag(c),walk(c))for c in kids]
            n=len(bag)
            if n==1:return [word]
            def score(i,j):
                a=bag[i][0];b=bag[j][0]
                base=self.probability(p,g,q,a,b)
                s=math.log(base/(1-base))
                if adjust and p==6:
                    # English object phrases precede unmarked temporal adjuncts.
                    def rank(t):
                        rel=t[0]
                        if rel<0:return 0
                        k=TYPES[rel]
                        if k in ('obj','iobj','compound:prt'):return 1
                        if k.startswith('obl'):return 2 if t[3] else 3
                        return 0
                    l,r=rank(a),rank(b)
                    if l*r and l!=r:s+=(4 if l<r else -4)
                return min(8,max(-8,s))
            weights=[[score(i,j) if i!=j else 0 for j in range(n)]for i in range(n)]
            if n>9:order=sorted(range(n),key=lambda i:-sum(weights[i]))
            else:
                # maximize the sum of precedence log-odds over all local permutations.
                states=[(0.,())]
                for bits in range(1,1<<n):
                    opt=None
                    for i in range(n):
                        if not bits>>i&1:continue
                        score0,seq=states[bits^(1<<i)]
                        v=score0+sum(weights[j][i] for j in seq)
                        if opt is None or v>opt[0]+1e-10:opt=(v,seq+(i,))
                    states.append(opt)
                order=states[-1][1]
            return [t for i in order for t in bag[i][1]]
        return walk(normalize(node))
