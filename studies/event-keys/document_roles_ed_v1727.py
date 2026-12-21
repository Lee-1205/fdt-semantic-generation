"""Recover a rejected short event from other accepted role slots of this document only."""
import numpy as np
def recover(docs,pack,z,keys,active,raw,aux,op,times,panel,tags,cls,verb,tick):
    # No question, strings, annotated slots, future document or global episode history.
    # Only numeric states confirmed by an earlier pass over this same memory.
    n=len(docs['o'])-1;fix={};support={}
    for d in range(n):
        if not d%4:tick()
        s=docs['s'][docs['o'][d]:docs['o'][d+1]]
        good=s[active[s]]
        # No dependence on the version of a word used for the question.
        actors=keys[good,0];patients=pack['roles'][good,6]
        clean=(~pack['scope'][good,1]&~pack['required'][good,0]&~pack['scope'][good,2])
        patients=patients[clean]
        for i in np.unique(s[~active[s]]):
            l,r=z['o'][i:i+2]
            if r-l not in (4,6) or not times[r-1] or times[l:r-1].any():continue
            neg=r-l==6;v=r-3;b=r-2
            if op[l:r].sum()!=2*int(neg) or aux[l:r].sum()!=int(neg):continue
            if neg and not(aux[l+1,3] and op[l+2,3]):continue
            if tags[panel['g'][l]]!='NNP':continue
            if cls['rel'][panel['F'][l,2:53].argmax()]!='nsubj' or cls['rel'][panel['F'][v,2:53].argmax()]!='root':continue
            if not neg and tags[panel['g'][v]]!='VBD':continue
            if not verb[v,int(not neg)]:continue
            evidence=[(actors@raw['prior'][l,0]>.9999).sum(),(patients@raw['residual'][b,0]>.9999).sum(),
                       (keys[good,1]@raw['prior'][v,int(not neg)]>.9999).sum()]
            if min(evidence)<1:continue
            order=[l,v,b,r-1];forms=[0,int(not neg),0,0]
            reps=raw['residual'][order,forms];codes=raw['prior'][order,forms]
            if not(reps.any(1).all() and codes.any(1).all()):continue
            fix[d,int(i)]=(reps,codes[[0,1,3]],int(neg))
            support[d,int(i)]=list(map(int,evidence))
    return fix,support
