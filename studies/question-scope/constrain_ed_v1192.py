"""V1192. Limit out-of-vocabulary tag repair to potential inverted questions.
No gold or example IDs. A lexical verb licenses the subject after an auxiliary."""
import numpy as np

def constrained(lines,g,base,fuzzy,guard):
    t=g['tags'];result=base.copy();offset=0
    stats=dict(inversion=0,subject=0,verb=0,object=0)
    for i,s in enumerate(lines):
        if i%128==0:guard()
        a=offset;offset+=len(s)
        if len(s)<4:continue
        def tag(j):return t[base[a+j]]
        def candidate(j):return t[fuzzy[a+j]]
        h=int(tag(0)=='WRB')
        # Only simple finite auxiliary questions. Keep coordination and embedded
        # clauses unchanged. Confirm licensing by a following base verb.
        if not (tag(h)=='MD' or g['forms'].get(s[h].lower()+'|'+tag(h))=='do'):continue
        j=h+1
        if j<len(s) and s[j].lower() in ("n't","n\u2019t"):j+=1
        if j+2>=len(s):continue
        if tag(j)!='PRP' and not (s[j].istitle() and (candidate(j)in ('NNP','NN')or tag(j)=='NNP')):continue
        k=j+1
        if tag(k)=='RB':k+=1
        if k+1>=len(s):continue
        word=s[k].lower()
        if not s[k].isalpha() or not s[k].islower():continue
        if tag(k)!='VB' and 'v'not in g['known'].get(word,()):continue
        if tag(k)!='VB' and g['forms'].get(word+'|'+tag(k),word)!=word:continue
        if tag(k)!='VB' and any(word.endswith(e) for e in ('ing','ed')) and not word+'|VB' in g['forms']:continue
        stats['inversion']+=1
        if tag(j)!='PRP' and candidate(j)in ('NNP','NN')and s[j].lower()not in g['seen']:
            result[a+j]=fuzzy[a+j]
            stats['subject']+=int(tag(j)!=candidate(j))
        stats['verb']+=int(tag(k)!='VB')
        result[a+k]=t.index('VB')
        if s[k+1].istitle()and candidate(k+1)=='NNP' and s[k+1].lower()not in g['seen']:
            result[a+k+1]=fuzzy[a+k+1]
            stats['object']+=int(tag(k+1)!='NNP')
    assert offset==len(base)==len(fuzzy)
    return result,stats
