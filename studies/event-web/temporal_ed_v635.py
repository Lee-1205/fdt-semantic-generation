"""Localizes stranded prepositions and nominals next to a bare date in a predicted grammar tree.
All order and lexical position information is unavailable. No new word or predicate."""
from collections import Counter
from graph_ed_v604 import TYPES
from order_ed_v605 import normalize
def bare_dates(train):
    from text_ed_v598 import norm,split
    counts=Counter();bad=Counter();parents=Counter();heads=0;marked=0
    for row in train:
        arc=row['arcs'];tokens=[norm(w)for w in split(row['x'])]
        for i,(h,t)in enumerate(arc,1):
            if h<=0 or TYPES[t]!='obl:unmarked':continue
            w=tokens[i-1];heads+=1;counts[w]+=1
            kids=[TYPES[r] for a,r in arc if a==i]
            if 'case'in kids:marked+=1
            if any(k in kids for k in ['case','det','compound']):bad[w]+=1
    # Restrict temporal deixis to words with at least ten training examples.
    dates={w for w in ('today','tonight','yesterday','tomorrow')if counts[w]>=10 and not bad[w]}
    return dates,heads,marked,[(w,counts[w],bad[w])for w in ('today','tonight','yesterday','tomorrow')]
def tag(x):return TYPES[x[0]]
def restructure(node,dates):
    if not node:return None,[]
    flags=[]
    def visit(x):
        t,p,w,c=x
        kids=[visit(z)for z in c]
        if p==6:
            matched=[n for n in kids if tag(n)=='obl:unmarked' and n[2]in dates and n[3]]
            if len(matched)==1:
                d=matched[0];m=list(d[3])
                bare=(*d[:3],())
                others=[n for n in kids if n is not d]
                if len(m)==1 and tag(m[0])=='case' and not m[0][3]:
                    options=[n for n in others if tag(n)=='obl'and n[1] in (1,2) and not n[3]and n[2]not in dates]
                    if len(options)==1:
                        target=options[0]
                        kids=[n for n in others if n is not target]+[bare,(*target[:3],tuple(m))]
                        flags.append('case')
                elif all(tag(n)in ('compound','det')for n in m):
                    det=[n for n in m if tag(n)=='det'and not n[3]]
                    nested=[n for n in m if tag(n)=='compound' and n[1]in (1,2)]
                    def governed(n):return sum(tag(y)=='case'for y in n[3])==1
                    options=[n for n in others if tag(n)=='obl'and n[1]in (1,2)and governed(n)and all(tag(y)!='det'for y in n[3])]
                    if len(nested)==1 and len(det)<=1 and len(det)+1==len(m) and governed(nested[0]) and not(det and any(tag(y)=='det' for y in nested[0][3])):
                        n=nested[0]
                        kids=others+[bare,(TYPES.index('obl'),n[1],n[2],tuple(sorted(list(n[3])+det)))]
                        flags.append('promote')
                    elif len(det)==len(m)==len(options)==1:
                        target=options[0]
                        kids=[n for n in others if n is not target]+[bare,(*target[:3],tuple(sorted(list(target[3])+det)))]
                        flags.append('det')
        return t,p,w,tuple(sorted(kids))
    return visit(normalize(node)),flags
