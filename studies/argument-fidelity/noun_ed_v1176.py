"""Frozen readout with an independent reversal of argument vectors. No source locations or text."""
import numpy as np
from read_ed_v1147 import express
from order_ed_v1155 import render
from lex_ed_v1164 import extend,candidates

def process(z,load,read,guard):
    vocab=np.asarray(read(1114,'vocab'));V=read(900,'keys')['vocab']
    r=read(1119,'spell');rules=r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']}
    old=load(1150,'layout')['above'];stats=load(1155,'learned')['stats']
    dist=dict(load(1163,'projection'));dist['R']=load(1165,'maps')['residual24']
    cut=read(1165,'comparison')['residual24']['cut']
    known=dict(load(1166,'reader'));backup=dict(load(1140,'decoder'))
    lem=read(1174,'inflections');ad=load(1174,'cues')['ad']
    T=z.pop('P');extra=z.pop('backup')
    assert set(z)=={'kind','offset','neg','modes'} and z['offset'][-1]==len(T)==len(extra)
    assert T.shape[1]==241 and extra.shape[1]==192
    mat=np.column_stack([T,extra])
    U,inv=np.unique(mat,axis=0,return_inverse=True)
    inv=inv.reshape(-1)
    assert np.array_equal(U[inv],mat)
    A=np.zeros((len(U),337),'f');A[:,:241]=U[:,:241]
    _,ok,ws=express(A[:,None,:],U[:,None,241:],known,known,rules,vocab,backup,guard)
    base=[w if valid else None for w,valid in zip(ws[:,0].tolist(),ok[:,0].tolist())]
    raw=extend(base,A,dist,V,rules,cut,guard)[0]
    idx,peak,gap,g=candidates(A,dist,guard)
    noun=raw.copy()
    for j,i in enumerate(idx):
        if base[j] is not None or not raw[j] or g[j] not in (23,24):continue
        root=lem.get(str(i))
        if root and root.isalpha() and root.isascii()and root.islower():noun[j]=root
    early=((A[:,:192]@ad.T).max(1)>.99)
    counter=inv.copy();h=z['offset'][:-1]
    counter[h],counter[h+2]=inv[h+2],inv[h]
    assert (z['kind'][h]==0).all()and(z['kind'][h+2]==2).all()
    for label,words,route in [('bind',raw,inv),('noun',noun,inv),('front',noun,inv),('exchange',noun,counter)]:
        guard()
        # Moving the index in this cache moves all 433 coordinates as a single unit.
        seq=[words[j]for j in route]
        assert all(w is None for w,row in zip(seq,U[route])if not row[:192].any()and not row[241:].any())
        r=render(z,seq,stats,old,'normal')
        if label in ('front','exchange'):
            first=(z['kind']==17)&early[route]
            for j,(l,u)in enumerate(zip(h,z['offset'][1:])):
                if not first[l:u].any():continue
                ix=sorted(r['order'][j],key=lambda a:not first[l+a])
                r['order'][j]=ix
                sub=[seq[l+a] for a in ix]
                r['out'][j]=' '.join(sub) if all(sub)else None
        yield label,dict(r,values=seq)
