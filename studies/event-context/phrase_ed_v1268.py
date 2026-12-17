"""Frozen readout with an independent reversal of argument vectors. No source locations or text."""
import numpy as np
from read_ed_v1147 import express
from order_ed_v1155 import render
from lex_ed_v1164 import extend,candidates

def lexical(z,load,read,guard):
    vocab=np.asarray(read(1114,'vocab'));V=read(900,'keys')['vocab']
    r=read(1119,'spell');rules=r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']}
    dist=dict(load(1163,'projection'));dist['R']=load(1165,'maps')['residual24']
    cut=read(1165,'comparison')['residual24']['cut']
    known=dict(load(1166,'reader'));backup=dict(load(1140,'decoder'))
    lem=read(1174,'inflections');ad=load(1174,'cues')['ad']
    T=z['P'];extra=z['backup']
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
    from lexeme_ed_v1224 import project_weak
    weak,info=project_weak(z,load,read,guard)
    return [w or noun[i]for w,i in zip(weak,inv,strict=True)]

def readout(z,q,load,read,guard):
    assert set(q)=={'P','backup','role','strict','live','missing','X'}
    n=len(q['live'])
    assert q['P'].shape==(n,3,241) and n==len(z['modes'])
    # Append one null vector as a check on the lexical readout.
    def flat(k):return np.vstack((q[k].reshape(n*3,-1),np.zeros_like(q[k][0,:1])))
    terms=lexical(dict(z,P=flat('P'),backup=flat('backup')),load,read,guard)
    assert terms[-1] is None
    ans=[]
    for j,(on,t)in enumerate(zip(q['live'],q['strict'])):
        values=[terms[3*j+k]for k in np.flatnonzero(on)]
        text=' '.join(values)if values and all(values)else None
        ans.append(dict(values=values,text=text,role=int(q['role'][j]),strict=bool(t)))
    return ans
