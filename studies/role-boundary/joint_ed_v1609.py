"""Constrained fallback for ONE simple transitive event. Never parse complex scope by dropping words."""
from frame_ed_v1602 import analyze

def joint(tags, roles, fn, avail, op, nominal, enable_number=True, enable_syntax=True):
    # Candidate columns are surface, past lemma, plural lemma.
    n=len(fn)
    if n<3 or not (n==len(tags)==len(roles)==len(op)==len(avail)==len(nominal)):
        return None,{},0
    if any((o[0] and not o[3]) or o[1] or o[2] for o in op):
        return None,{},0
    if any(bool(o[3])!=(f=='not') for o,f in zip(op,fn)):
        return None,{},0
    old=analyze(tags,roles,fn)
    if old is not None:
        return old,{},0
    end=n-int(fn[-1]=='time')
    if end<3:return None,{},0
    passive=fn[end-2]=='by'
    if passive:
        v=end-3
        if v<2:return None,{},0
        aux=v-1-int(fn[v-1]=='not')
        if aux<1 or fn[aux] not in ('was','were') or tags[end-2]!='IN' or roles[end-2]!='case':
            return None,{},0
        a,b=end-1,aux-1
        lo=0
    else:
        a,v,b=0,3 if fn[1]=='do' else 1,end-1
        if v>=b or any(f in ('by','was','were','be') for f in fn[:end]):return None,{},0
        lo=v+1
    det=lo<b and fn[lo]=='article'
    lo+=int(det)
    if lo>b or b-lo>2:return None,{},0
    count=lo<b and bool(op[lo][5])
    if any(o[4] or (o[5] and i!=lo) for i,o in enumerate(op)):return None,{},0
    if count and not avail[b,2]:return None,{},0
    if not count and lo<b and tags[lo]=='CD':return None,{},0
    if b-lo-int(count)>1:return None,{},0
    # Permit one optional noun modifier. No complement, adverb or negation insertion.
    if b>lo+int(count) and tags[b-1] not in ('JJ','JJR','JJS','NN','NNP','VBG','VBN'):
        return None,{},0
    p,r=list(tags),list(roles)
    select={}
    if enable_number and count:
        p[lo]='CD';p[b]='NNS';select[b]=2
    if enable_syntax:
        # At least two independent signals from morphology, root, subject, object and auxiliary.
        past=passive or v==1
        signals=int(roles[v]=='root')+int(roles[a] in ('nsubj','obl:agent','obl'))+int(roles[b] in ('nsubj:pass','obj'))+int(passive or not past)+int(past and avail[v,1])
        if signals<2:return None,{},0
        if not past and (fn[2]!='not' or tags[v] not in ('VB','VBP') or roles[v]!='root'):
            return None,{},0
        if past and avail[v,1]:
            p[v]='VBN' if passive else 'VBD';select[v]=1
        elif past and (roles[v]!='root' or tags[v] not in (('VBN','VBD') if passive else ('VBD',))):
            return None,{},0
        r[v]='root'
        for j,expected in ((a,'obl:agent' if passive else 'nsubj'),(b,'nsubj:pass' if passive else 'obj')):
            if p[j] not in ('NN','NNP','PRP','NNS','NNPS'):
                if not nominal[j] or not avail[j,0] or p[j] in ('IN','DT','CC','MD','TO','CD'):
                    return None,{},0
                p[j]='NNP';select[j]=0
            r[j]=expected
    f=analyze(p,r,fn)
    if f is None:return None,{},0
    return f,select,sum((x,y)!=(u,v) for x,y,u,v in zip(tags,roles,p,r))

def nominal_evidence(lex,g):
    ids=[g['tags'].index(t) for t in ('NN','NNP','NNS','NNPS','PRP')]
    def allow(w):
        h=g['seen'].get(w)
        return 'n' in g['known'].get(w,[]) or h is None or any(h[j] for j in ids)
    return [allow(w) for w in lex]
