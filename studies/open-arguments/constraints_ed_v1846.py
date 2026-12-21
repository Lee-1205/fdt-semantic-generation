"""Morphology gates for licensed arguments, not keyed to any test family."""
from frame_ed_v1602 import analyze
def licensed(w,g):
    # Do not infer people from individual letters, numbers, mixed punctuation or
    # a productively adverbial suffix, unless a proper reading was attested.
    if len(w)<2 or not w.isascii() or not w.isalpha():return False
    tags=g['tags'];hist=g['seen'].get(w)
    if hist and hist[tags.index('NNP')]+hist[tags.index('NNPS')]>sum(hist)*.5:return True
    a=g['endings'].get(w[-2:])
    if a and sum(a)>128 and a[tags.index('RB')]>sum(a)*.6:return False
    return True

def attempt(p,r,fn,op,have,can,verb,tense):
    # Two open names, or one open subject with do-support. Select only a complete,
    # finite transitive clause. Agreement and polarity must be justified.
    fail=None,{},0,0
    if any((t[0] and not t[3])or t[1]or t[2]or bool(t[3])!=(k=='not')for t,k in zip(op,fn)):return fail
    n=len(p)-int(fn[-1]=='time')
    if n<3 or n>7:return fail
    passive=fn[n-2]=='by'
    neg='not' in fn
    if fn.count('not')!=int(neg):return fail
    if passive:
        if n!=5+neg or fn[1]!='was' or (neg and fn[2]!='not') or p[n-2]!='IN' or r[n-2]!='case':return fail
        a,v,b=n-1,n-3,0
    else:
        a,v,b=0,1+2*neg,n-1
        if neg and (fn[1:3]!=['do','not']or p[1:3]!=['VBD','RB']):return fail
        if v>=b:return fail
    if not can[a] or fn[a] or fn[v] or fn[b]:return fail
    choice=0 if neg and not passive else 1
    if not have[v,choice] or not verb[v,choice]:return fail
    if choice==1 and not tense[v,int(passive)]:return fail
    t=list(p);s=list(r);edits={v:choice}
    if can[b]:
        # Exactly two bare arguments and a verb. No other content discarded.
        if not passive and b!=v+1:return fail
        t[b]='NNP';kind=7
    elif not passive and neg and n in (6,7) and fn[v+1]=='article':
        if p[v]not in ('VB','VBP') or r[v]!='root' or r[1]!='aux' or r[b]!='obj':return fail
        if n==7:
            if not op[b-1,5] or not have[b,2]:return fail
            t[b]='NNS';t[b-1]='CD';edits[b]=2
        elif not have[b,0] or t[b]not in ('NN','NNP'):return fail
        kind=8
    else:return fail
    t[a]='NNP';s[a]='obl:agent' if passive else 'nsubj'
    t[v]='VBN' if passive else 'VB' if neg else 'VBD'
    s[v]='root';s[b]='nsubj:pass'if passive else 'obj'
    f=analyze(t,s,fn)
    if not f or (f.actor,f.predicate,f.patient)!=(a,v,b) or f.negative!=neg or f.passive!=passive:return fail
    return f,edits,1,kind
