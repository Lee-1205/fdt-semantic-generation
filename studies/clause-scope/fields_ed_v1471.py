"""V1471. Recipient, quantifier and two scopes. Missing internal roles prevent realization."""
import numpy as np
from lexical_ed_v1166 import lookup
from residual_ed_v1165 import project

def build(lines,a,rows,g,cls,index,code,B,aliases,guard):
    assert np.array_equal(a.o,np.r_[0,np.cumsum([len(z)for z in lines])])
    P=lookup(lines,a.g,g,index,code,B,guard)
    raw=[w.lower().replace("’","'") for line in lines for w in line]
    tag=np.asarray(g['tags'])[a.g];gov=np.asarray(cls['rel'])[a.F[:,2:53].argmax(1)]
    coarse=np.asarray(cls['pos'])[a.F[:,53:].argmax(1)]
    vec=np.column_stack([P,np.eye(49,dtype='f')[a.g]])
    N=len(rows);extra=np.zeros((N,6,2,3,241),'f')
    flags=np.zeros((N,4),'?');ind=np.zeros((N,241),'f');qty=np.zeros_like(ind)
    negative=np.zeros((N,2,2),'?')
    opener=np.zeros_like(ind);temporal=np.zeros_like(ind);trailing=np.zeros_like(ind)
    choices=[]
    def aux(b,h):
        f=raw[b]+'|'+tag[b]
        match=aliases.get(f+'|'+tag[h],aliases.get(f))
        if not match or not raw[b].startswith("'"):return vec[b]
        key,t=match[0].split('|');ix=index[key]
        r=project(code['address'][[ix]],code['mass'][[ix]],B,guard)[0]
        return np.r_[r,np.eye(49,dtype='f')[g['tags'].index(t)]]
    for i,(u,p,k,s,q,r) in enumerate(rows):
        guard();held=set(rows[i])
        flags[i,0]=a.rel['expl'][u]>.5 or a.rel['nsubj:pass'][u]>.5
        def note(b,j,m,d):
            if b in held:flags[i,1]=True
            held.add(b);choices.append([i,j,m,d,b])
        for j,h,start in [(0,u,max(a.lb[u],u-5)),(3,s,k+1),(5,r,q+1)]:
            left=[]
            for b in range(h-1,start-1,-1):
                if tag[b] in ('DT','PRP$','PDT','JJ','JJR','JJS','CD','POS') or gov[b] in ('amod','det','nmod:poss','nummod','compound','flat') and a.arc(b,h)>.06:
                    left.append(b)
                elif j==5 and tag[b] in ('VBG','VBN') and b==h-1:
                    left.append(b)
                elif j==5 and b+1 in left and tag[b+1]=='CD' and (tag[b] in ('IN','RB','RBR') or gov[b]=='advmod'):
                    qty[i]=vec[b];note(b,7,0,0);break
                else:break
            if len(left)>3:flags[i,1]=True
            for d,b in enumerate(left[::-1][:3]):extra[i,j,0,d]=vec[b];note(b,j,0,d)
        for j,h,left in [(1,p,u),(4,q,s)]:
            zone=int(j==4)
            for side,scope in enumerate([range(left+1,h),range(q+1,r) if j==4 else ()]):
                seq=[]
                for b in scope:
                    if b in held:continue
                    if raw[b] in ("n't",'not'):
                        if negative[i,zone].any():flags[i,1]=True
                        negative[i,zone,side]=True;note(b,8+zone,side,0);continue
                    if side and (gov[b]=='iobj' or tag[b]=='PRP' and b==q+1) and not ind[i].any():
                        ind[i]=vec[b];note(b,6,0,0);continue
                    if (not side and (tag[b]in ('RB','RBR','RBS','MD','RP','TO') or coarse[b]in ('AUX','ADV','PART') or gov[b] in ('aux','cop','advmod')and a.arc(b,h)>.08)) or (side and gov[b]in ('advmod','compound:prt')and a.arc(b,h)>.15):
                        seq.append(b)
                if len(seq)>3:flags[i,1]=True
                for d,b in enumerate(seq[:3]):extra[i,j,side,d]=aux(b,h);note(b,j,side,d)
        # Keep a leading conditional or inverted operator in its own field.
        f=min(held)-1
        if f>=a.lb[u] and (tag[f]=='MD' or coarse[f]=='AUX' or tag[f]=='IN' and gov[f]=='mark'):
            opener[i]=vec[f];note(f,10,0,0);f-=1
        if f>=a.lb[u] and tag[f]=='RB' and gov[f] in ('advmod','obl:unmarked'):
            temporal[i]=vec[f];note(f,11,0,0)
        if r+1<a.ub[u] and (gov[r+1]=='obl:unmarked' or tag[r+1]=='RB' and gov[r+1]=='advmod'):
            trailing[i]=vec[r+1];note(r+1,12,0,0)
        flags[i,2]=any(b not in held for b in range(min(held),r+1))
        flags[i,3]=any(tag[b] in (chr(96)*2,"''",',',':','.') for b in range(u,r+1))
    core=vec[rows]
    message=dict(core=core,extra=extra,recipient=ind,qualifier=qty,opener=opener,temporal=temporal,trailing=trailing,negative=negative,overflow=flags.any(1))
    return message,dict(rows=rows,fields=np.asarray(choices,dtype='i').reshape(-1,5),flags=flags)
