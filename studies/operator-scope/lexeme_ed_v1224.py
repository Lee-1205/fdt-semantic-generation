"""Root family projection inside D. Do not admit source indices, spellings or examples."""
import numpy as np
from read_ed_v1147 import express
from spelling_ed_v1120 import spelling
from components_ed_v1096 import unit
from collections import defaultdict

def project_weak(z,load,read,guard):
    assert set(z)=={'P','kind','offset','neg','modes','backup','clitic','scope'}
    roots=read(1096,'roots')
    with load(1096,'model')as f:W=f['lex']
    R=load(1222,'map')['R']
    vocab=np.asarray(read(1114,'vocab'))
    r=read(1119,'spell');rules=r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']}
    known=dict(load(1166,'reader'));backup=dict(load(1140,'decoder'))
    inv_ex=defaultdict(set)
    for key,names in read(1094,'grammar')['irregular'].items():
        if not key.endswith('ves|n') or len(names)!=1:continue
        if names[0].endswith(('f','fe')):inv_ex[names[0]].add(key[:-2])
    mat=np.column_stack([z['P'],z['backup']])
    U,inv=np.unique(mat,axis=0,return_inverse=True);inv=inv.reshape(-1)
    x=np.zeros((len(U),337),'f');x[:,:241]=U[:,:241]
    _,ok,_=express(x[:,None,:],U[:,None,241:],known,known,rules,vocab,backup,guard)
    weak=(~ok[:,0]) & np.any(x[:,:192]!=0,axis=1)
    pick=np.flatnonzero(weak)
    write=[None]*len(x);mark=np.zeros(len(x),bool)
    for start in range(0,len(pick),192):
        guard()
        ix=pick[start:start+192]
        scores=unit(x[ix,:192]@R)@W.T
        assert np.isfinite(scores).all()
        win=scores.argmax(1);row=np.arange(len(ix))
        mx=scores[row,win];scores[row,win]=-2
        valid=(mx>.70)&(mx-scores.max(1)>.02)
        for j,k in enumerate(ix):
            lemma=roots[win[j]]
            if not valid[j] or not lemma.isascii()or not lemma.isalpha():continue
            t=int(x[k,192:241].argmax())
            out=spelling(lemma,t,rules[1]) if t in (26,39,40,41,43)else lemma
            if t==26 and len(inv_ex[lemma])==1:
                mark[k]=True;out=next(iter(inv_ex[lemma]))
            write[k]=out
    assert all(not w or valid for w,valid in zip(write,weak,strict=True))
    return [write[k]for k in inv],dict(rows=len(inv),weak=int(weak[inv].sum()),exceptions=int(mark[inv].sum()))

def realize(z,y,words):
    seq=[u or v for u,v in zip(words,y['values'],strict=True)]
    def emit(l,pos):
        a=[seq[l+j]for j in pos]
        return ' '.join(a) if all(a)else None
    return dict(order=y['order'],values=seq,out=[emit(l,p)for l,p in zip(z['offset'][:-1],y['order'],strict=True)])

def exchange(h,x):
    w=x.copy()
    for j in h:w[j],w[j+2]=w[j+2],w[j]
    return w
