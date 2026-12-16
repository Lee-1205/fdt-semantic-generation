"""Build a productive decoder vocabulary using TRAIN types only.
An inflection is a candidate, not a forced choice. Never see the lexical test inventory.
"""
from collections import Counter
def forms(train):
    # Derive suffix productivity from pairs of observed stems and derived types.
    roots=sorted(t for t in train if t.isalpha() and 3<=len(t)<=15)
    seen=set(train);support=Counter()
    for t in roots:
        for j in range(3,len(t)):
            if t[:j] in seen and len(t)-j<=4:
                support[t[j:]]+=1
    suffix=sorted(k for k,n in support.items()if n>=110)
    new={t+s for t in roots for s in suffix if len(t+s)<=16}
    for t in roots:
        if t.endswith('e') and 'ing' in suffix:new.add(t[:-1]+'ing')
        if t.endswith('y') and 's' in suffix:new.add(t[:-1]+'ies')
        if t.endswith('y') and 'ed' in suffix:new.add(t[:-1]+'ied')
    return sorted(t for t in new-seen if len(t)<=16),{s:support[s] for s in suffix}
