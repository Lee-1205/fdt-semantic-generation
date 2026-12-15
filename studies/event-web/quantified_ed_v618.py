"""V618. Selective post-lexical correction for quantified reports.
Use only roles and realized lexical nodes. No ground truth, alignments, source or template.
"""
from graph_ed_v604 import TYPES
from collections import Counter
from partitive_ed_v608 import order
def label(g):return TYPES[g[0]]
def cast(n,tag,kids=None):
    return TYPES.index(tag),n[1],n[2],tuple(sorted(n[3]if kids is None else kids))
def revise(graph,lexicon):
    edits=Counter()
    def walk(node):
        r,p,val,children=node
        c=[walk(k)for k in children]
        def done():return r,p,val,tuple(sorted(c))
        if val not in lexicon or p!=6 or any(label(k) in ('aux:pass','nsubj:pass','ccomp') and k[1] not in (1,2) for k in c):return done()
        candidates=[]
        for rec in c:
            if rec[1] not in (1,2,5) or label(rec)not in ('nsubj','obj','iobj','obl:unmarked','ccomp'):continue
            if any(label(v)=='case'for v in rec[3]):continue
            # Require distinct overt matrix subject. No guessed speaker.
            if len([k for k in c if label(k)=='nsubj'and k is not rec])!=1:continue
            for sub in rec[3]:
                if sub[1]!=6 or label(sub) not in ('acl','acl:relcl','advcl','ccomp'):continue
                mark=[k for k in sub[3] if k[2]=='that' and not k[3] and label(k)in ('mark','nsubj','obj')]
                if len(mark)!=1:continue
                overt=[k for k in sub[3] if k[2] not in ('that','?') and label(k)=='nsubj']
                objects=[k for k in sub[3] if k[2] not in ('that','?') and label(k)=='obj']
                if len(overt)!=1 or len(objects)!=1 or not any(label(q)=='nummod' and q[2]!='?' for q in objects[0][3]):continue
                if not any(label(k) in ('obl','obl:unmarked','advmod') and k[2]!='?' for k in sub[3]):continue
                candidates.append((rec,sub,mark[0]))
        if len(candidates)==1:
            rec,sub,mark=candidates[0]
            c.remove(rec)
            c.extend([cast(rec,'iobj',[v for v in rec[3] if v is not sub]),cast(sub,'ccomp',[cast(v,'mark') if v is mark else v for v in sub[3]])])
            edits['quantified']+=1
        return done()
    return (walk(graph) if graph else None),dict(edits)
def adjusted(g,q,grammar,table):
    n,edits=revise(g,table)
    words=order(grammar,q,n)
    return dict(graph=n,question=q,words=words,phrase=' '.join(words).replace(" n't","n't").replace(" '","'"),changes=edits)
