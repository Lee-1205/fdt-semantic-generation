"""Conservative graph reattachment using valency counts from training only.
This is post-lexical graph repair, not a neural feature or a decoder shortcut.
"""
from collections import Counter
from graph_ed_v604 import TYPES
from text_ed_v598 import norm,split
from partitive_ed_v608 import order
def templates(train):
    c=Counter()
    for row in train:
        lemmas=list(map(norm,split(row['x'])))
        io={h for h,r in row['arcs']if TYPES[r]=='iobj' and h>0}
        cc={h for h,r in row['arcs']if TYPES[r]=='ccomp' and h>0}
        for h in io & cc:
            if row['tag'][h-1][0]==6:c[lemmas[h-1]]+=1
    return {k:v for k,v in c.items() if v>=2}
def rule(graph,lexicon):
    edits=Counter()
    def typ(g):return TYPES[g[0]]
    def retype(n,rel,kids=None):
        return TYPES.index(rel),n[1],n[2],tuple(sorted(kids))if kids is not None else n[3]
    def walk(node):
        r,p,val,children=node
        c=[walk(y) for y in children]
        def done():return r,p,val,tuple(sorted(c))
        if val not in lexicon or p!=6 or any(typ(k)in ('aux:pass','nsubj:pass')for k in c):return done()
        # An overt subject plus an independent object in the subordinate predicate:
        # the complementizer cannot also be the missing subject/object of a relative.
        pairs=[]
        for rec in c:
            if typ(rec)not in ('obj','iobj','nsubj') or rec[1]not in (1,2,5):continue
            if not any(typ(t)=='nsubj' and t is not rec for t in c):continue
            for content in rec[3]:
                if typ(content)not in ('acl','acl:relcl') or content[1]!=6:continue
                conn=[k for k in content[3] if k[2]=='that' and typ(k)in ('mark','obj') and not k[3]]
                if len(conn)!=1:continue
                if not any(typ(k)=='nsubj'and k[2]not in ('that','?')for k in content[3]):continue
                if not any(typ(k)=='obj'and k[2]not in ('that','?')for k in content[3]):continue
                pairs.append((rec,content,conn[0]))
        if len(pairs)==1 and not any(typ(k)=='ccomp'for k in c):
            rec,content,conn=pairs[0]
            c.remove(rec)
            c.append(retype(rec,'iobj',[k for k in rec[3]if k is not content]))
            c.append(retype(content,'ccomp',[retype(k,'mark') if k is conn else k for k in content[3]]))
            edits['lift']+=1
        return done()
    def canonical(z):return (z[0],z[1],z[2],tuple(sorted(canonical(k) for k in z[3])))
    out=walk(canonical(graph)) if graph else None
    return out,dict(edits)
def apply(g,q,grammar,table):
    n,changes=rule(g,table)
    words=order(grammar,q,n)
    return dict(graph=n,question=q,words=words,phrase=' '.join(words).replace(" n't","n't").replace(" '","'"),changes=changes)
