from pathlib import Path
import re,json,hashlib,sys
from collections import Counter
root=Path("research/artifacts/ed_ewt_r217_dec15")
def corpus(k):
    assert k in ("train","dev")
    text=(root/f'en_ewt-ud-{k}.conllu').read_text('utf8')
    for part in text.strip().split('\n\n'):
        w=[s.split('\t')for s in part.splitlines() if s.split('\t')[0].isdigit()]
        if not w:continue
        x=next(s[9:]for s in part.splitlines()if s.startswith('# text = '))
        v=next(q for q in w if q[7]=='root')
        yield x,w,v,[z for z in w if z[6]==v[0]]

from text_ed_v598 import split,norm,units
def label(x,w,v,p):
    tokens=split(x)
    a=units(tokens)
    b=units([q[1] for q in w])
    assert ''.join(a)==''.join(b)==norm(x)
    # Score the visible token containing the final character of a UD head.
    ends=[];pos=0
    for i,t in enumerate(a):ends+=[i+1]*len(t)
    lookup={};pos=0
    features=[[0,0,0]for _ in a]
    coarse=['NOUN','PROPN','ADJ','ADV','PRON','VERB','AUX','ADP','DET','NUM','PART','CCONJ','SCONJ','PUNCT','INTJ','SYM','X']
    rels=['root','nsubj','obj','iobj','obl','nmod','amod','advmod','det','cop','aux','compound','conj','advcl','ccomp','xcomp','acl','nummod','punct','case','mark','flat']
    for t,form in zip(w,b):
        pos+=len(form)
        j=ends[pos-1];lookup[t[0]]=j
        k=t[7].split(':')[0]
        features[j-1]=[1+coarse.index(t[3]),1+rels.index(k) if k in rels else len(rels)+1,int(t[7].endswith(':pass'))]
    def slot(keys):
        return next((lookup[r[0]]for r in p if r[7]in keys),0)
    neg=next((lookup[r[0]]for r in p if r[2].lower()=='not'and r[7]=='advmod'),0)
    roles=[lookup[v[0]],slot({'nsubj','nsubj:pass'}),slot({'obj'}),neg,slot({'aux','aux:pass','cop'}),slot({'iobj'})]
    def child(parent,what):
        if not parent:return 0
        return next((lookup[t[0]]for t in w if t[6]==parent and t[7].split(':')[0] in what),0)
    sub=next((t[0]for t in p if t[7] in {'nsubj','nsubj:pass'}),None)
    obj=next((t[0]for t in p if t[7]=='obj'),None)
    ob=next((t[0]for t in p if t[7].split(':')[0]=='obl'),None)
    adv=next((lookup[t[0]]for t in p if t[2].lower()!='not'and t[7]=='advmod'),0)
    extra=[adv,lookup.get(ob,0),child(ob,['case']),child(ob,['det']),child(ob,['nummod']),slot({'compound:prt'})]
    for item in (sub,obj):extra += [child(item,[key])for key in ['det','nummod','amod','compound']]
    roles.extend(extra)
    typed=[int(v[3]=='VERB'),int(bool(slot({'nsubj:pass'}))),int('?' in x)]
    return dict(y=roles,tag=features,bits=typed,len=len(a),align=int(a==b),
                svo=int(typed[0] and slot({'nsubj'})>0 and roles[2]>0),shape=[t[7]for t in p],
                forms=[a[j-1]if j else '' for j in roles])
def build(watch):
    train=[];docs=[];score=[];vocab=Counter()
    seen=set()
    for k in ['train','dev']:
        for i,(x,w,v,p)in enumerate(corpus(k)):
            if not i%512:watch.check()
            row=label(x,w,v,p)
            if k=='train':
                seen.add(norm(x));train.append(dict(x=x,y=row['y'],tag=row['tag'],bits=row['bits']))
                vocab.update(units(split(x)))
            else:
                row.update(seen=norm(x)in seen,unknown=[t for t in units(split(x))if t not in vocab])
                docs.append(x);score.append(row)
    return train,docs,score
