"""V638 graph-only precedence. Frozen legacy objective and optimizer over permutations.
Counts are estimated solely from TRAIN. No incoming sequence indices."""
from order_ed_v605 import ClauseOrder,normalize,flag
from graph_ed_v604 import TYPES
from text_ed_v598 import norm,split
from collections import defaultdict,Counter
import math

class ContextOrder(ClauseOrder):
    def __init__(self,train,guard):
        super().__init__(train,guard)
        self.count=Counter()
        self.mode='off'
        for idx,row in enumerate(train):
            if not idx%128:guard()
            forms=[norm(w) for w in split(row['x'])]
            pos=[a[0] for a in row['tag']]
            kids=defaultdict(list)
            for j,(h,t) in enumerate(row['arcs'],1):
                if h>0 and TYPES[t]!='punct':kids[h].append(j)
            for h,ch in kids.items():
                p=pos[h-1]
                def key(j):return (-1 if j==h else row['arcs'][j-1][1],pos[j-1])
                items=ch+[h]
                for i in items:
                    for j in items:
                        if i>=j:continue
                        a,b=key(i),key(j)
                        if not self.active(a,b):continue
                        x,y=forms[i-1],forms[j-1]
                        self.count.update(self.keys_seen(p,a,b,x,y))
    @staticmethod
    def active(a,b):
        return any(i>=0 and TYPES[i] in ('advmod','neg','amod','aux','aux:pass','case','mark','cop')for i,_ in [a,b])
    @staticmethod
    def keys_seen(p,a,b,x,y):
        return [(p,a,b,x,None),(p,a,b,None,y),(p,a,b,x,y)]
    def adjust_word(self,p,a,b,x,y,s):
        if self.mode=='off' or not self.active(a[:2],b[:2]):return s
        if self.mode=='tie' and a!=b:return s
        left=self.keys_seen(p,a[:2],b[:2],x,y)
        right=self.keys_seen(p,b[:2],a[:2],y,x)
        base=1/(1+math.exp(-s))
        sites=[]
        for i,j in ((0,1),(1,0),(2,2)):
            u=self.count[left[i]];v=self.count[right[j]]
            if u+v>=4:
                q=(u+8*base)/(u+v+8)
                sites.append(math.log(q/(1-q))-s)
        if not sites:return s
        return s+sum(sites)/len(sites)
    def realize(self,packet,adjust=True):
        q,node=packet
        if node is None:return []
        def walk(u):
            g,p,word,kids=u
            bag=[((-1,p,0,None),[word])]+[(flag(c),walk(c))for c in kids]
            names=[word]+[c[2] for c in kids]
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
                s=self.adjust_word(p,a,b,names[i],names[j],s)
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


def slot_date(g,dates):
    """Exploratory extension for a single nominal under a deictic with determiner and case."""
    if not g:return None,0
    edits=0
    def visit(n):
        nonlocal edits
        r,p,w,ch=n
        kids=[]
        for c in ch:
            a,b,u,m=visit(c)
            if p==6 and TYPES[a]=='obl' and u in dates and len(m)==3 and all(not z[3] for z in m):
                by={TYPES[z[0]]:z for z in m}
                if set(by)=={'case','det','compound'} and by['compound'][1] in (1,2) and by['det'][2] in ('the','a','an') and by['compound'][2] not in dates and by['case'][2] not in ('since','until','during','before','after'):
                    h=by['compound']
                    kids.extend([(TYPES.index('obl:unmarked'),b,u,()),(a,h[1],h[2],tuple(sorted((by['case'],by['det']))))])
                    edits+=1
                    continue
            kids.append((a,b,u,m))
        return r,p,w,tuple(sorted(kids))
    return visit(g),edits
