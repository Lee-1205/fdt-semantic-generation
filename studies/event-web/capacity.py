"""Offline representation ceilings on EWT DEV. Never put these labels into an encoder or decoder."""
from collections import Counter,defaultdict
import re,json,sys
from pathlib import Path
from text_ed_v598 import split,norm
from data_ed_v602 import corpus,label
def lexical(s):
    return bool(re.fullmatch(r"[a-pr-y]{1,16}|n't|'(?:m|re|d|ll|ve|s)",norm(s)))
def measure():
    train=set();vocab=set()
    for x,*_ in corpus("train"):
        train.add(norm(x))
        vocab.update(norm(w)for w in split(x)if lexical(w))
    assert len(vocab)==14747
    result=defaultdict(Counter)
    # Keys for repeated, canonical clause nodes. Linked extensions only, with no position payload.
    clauses={'conj','advcl','acl','ccomp','xcomp','parataxis','csubj'}
    core={'nsubj','aux','cop','obj','iobj','obl','advmod','det','amod','nummod','case','compound'}
    extra={'nmod','cc','mark','fixed','flat','expl','appos','discourse','vocative','list','goeswith','reparandum'}
    for x,w,v,p in corpus("dev"):
        if norm(x)in train:continue
        t=[norm(z)for z in split(x)]
        rec=label(x,w,v,p)
        wanted={i+1 for i,z in enumerate(t)if any(c.isalnum()for c in z)}
        if not wanted:continue
        # A token may represent multiple annotated words. Use the same last-character score as V600.
        ends=[i+1 for i,z in enumerate(t)for c in z];j=0;mapping={};tree=defaultdict(list)
        for r in w:
            j+=len(norm(r[1]));mapping[r[0]]=ends[j-1];tree[r[6]].append((r[0],r[7].split(':')[0]))
        def reach(allowed):
            stack=[v[0]];seen=set()
            while stack:
                k=stack.pop()
                if k in seen:continue
                seen.add(k)
                stack.extend(c for c,rel in tree[k]if rel in allowed)
            return {mapping[k]for k in seen}
        configs={'six':set(rec['y'][:6]),'twenty':set(rec['y']),
                 'repeated':reach(core),'with_clauses':reach(core|clauses),'extended':reach(core|clauses|extra)}
        for group,active in [('all',True),('aligned',rec['align']),('long',len(wanted)>24),('svo',rec['svo']),('short',len(wanted)<=12)]:
            if not active:continue
            z=result[group];z['n']+=1;z['words']+=len(wanted)
            known=all(t[k-1]in vocab for k in wanted)
            for key,keep in configs.items():
                z[key]+=int(wanted<=keep);z[key+'_words']+=len(wanted&keep)
                z[key+'_vocab']+=int(known and wanted<=keep)
    return dict(result)
if __name__=='__main__':
    print(json.dumps(measure(),indent=1))
