"""Extend a projected two-clause message with typed, bounded modifiers.
No source spans, surface forms or lexical indices travel to the receiver.
"""
import numpy as np
from morph_ed_v1094 import propose
from residual_ed_v1165 import project

def extend(x,audit,lines,a,g,index,codes,B,loan,keys,ops,guard):
    rows=audit['rows'];N=len(rows)
    assert np.array_equal(a.o,np.r_[0,np.cumsum(list(map(len,lines)))])
    assert np.array_equal(x['overflow'],audit['flags'].any(1))
    raw=[w.lower().replace("’","'")for l in lines for w in l]
    tag=np.asarray(g['tags'])[a.g];basis=np.eye(49,dtype='f')
    alt=np.zeros(N,'?');quoted=np.zeros(N,'i1')
    pp=np.zeros((N,3,241),'f');attribute=np.zeros((N,2,241),'f')
    # 7 cells per role in the lexical reader: 3 left, head, 3 right.
    context=np.zeros((N,42),'?');plural=np.zeros((N,42),'?')
    genitive=np.zeros_like(context)
    prefix=np.zeros((N,2,241),'f')
    borrowed={w:j for j,w in enumerate(keys)if loan['ok'][j]}
    def base(w,t):
        key=propose(w,t,g);j=index.get(key)
        if j is None:return None
        v=project(codes['address'][[j]],codes['mass'][[j]],B,guard)[0]
        return np.r_[v,basis[g['tags'].index(t)]]
    def slot(u):
        v=base(raw[u],tag[u])
        return np.r_[np.zeros(192,'f'),basis[a.g[u]]] if v is None else v
    for i,(u,p,k,s,q,r)in enumerate(rows):
        guard()
        flags=audit['flags'][i];fields=audit['fields'][audit['fields'][:,0]==i]
        held=set(rows[i])|set(fields[:,-1])
        assert a.s[u]==a.s[r]
        gap=set(range(min(held),r+1))-held
        assert bool(gap)==bool(flags[2])
        # Repair only wholly typed spans. No arbitrary sequence of residual tokens.
        if raw[k]=='whether' and raw[k+1:k+3]==['or','not'] and {k+1,k+2}<=gap and k+3<=s:
            alt[i]=True;gap-={k+1,k+2}
        if p==u+4 and {u+1,u+2,u+3}<=gap and tag[u+1]in ('IN','TO') and tag[u+2]=='DT' and tag[u+3]in ('NN','NNS','NNP'):
            pp[i]=[slot(j)for j in range(u+1,p)];gap-=set(range(u+1,p))
        punct={j for j in range(u,r+1) if tag[j]in (chr(96)*2,"''",',',':','.')}
        if r>q+1 and r+1<a.ub[u] and r-1 in gap and raw[r-1]==raw[r+1]=='"' and not x['extra'][i,5,0].any():
            quoted[i]=1;gap.remove(r-1);punct.discard(r-1)
        elif r>=q+5 and set(range(r-4,r))<=gap and raw[r-4]==raw[r-1]=='"' and tag[r-3]in ('JJ','NN','NNP')and tag[r-2]in ('NN','NNS','NNP') and not x['extra'][i,5,0].any():
            quoted[i]=2;attribute[i]=[slot(r-3),slot(r-2)]
            gap-=set(range(r-4,r));punct-={r-4,r-1}
        if not (flags[:2].any() or gap or punct):x['overflow'][i]=False
        def recover(v,h,cell):
            if v[:192].any():return
            if tag[h]=='POS' and raw[h]=="'s":
                genitive[i,cell]=True;return
            key=propose(raw[h],tag[h],g);j=borrowed.get(key)
            if j is not None:
                v[:192]=loan['left'][j];context[i,cell]=True
            elif tag[h]in ('NNS','NNPS')and raw[h].endswith('s'):
                root=raw[h][:-1];vv=base(root,'NN')
                if vv is not None and 'n'in g['known'].get(root,[]) and not root.endswith(('s','x','z','ch','sh','y')) and propose(root,'NN',g)==root:
                    v[:]=vv;plural[i,cell]=True
        for j,h in enumerate(rows[i]):
            vec=x['core'][i,j]
            recover(vec,h,j*7+3)
            if j in (1,4) and not vec[:192].any() and tag[h] in ('VB','VBD','VBN','VBZ','VBG','VBP')and raw[h].count('-')==1:
                pre,word=raw[h].split('-')
                if pre not in ops['prefix'] or not word.isalpha():continue
                t=tag[h]
                if t=='VBD'and word.endswith('ed') and word+'|VBD'not in g['forms'] and word+'|VBN'in g['forms']:
                    t='VBN'
                vv=base(word,t);pref=base(pre,'AFX')
                if vv is not None and pref is not None and 'v' in g['known'].get(propose(word,t,g),[]):
                    prefix[i,int(j==4)]=pref;vec[:192]=vv[:192]
        for _,j,m,d,h in fields:
            if j>=6:continue
            cell=j*7+4*m+d
            recover(x['extra'][i,j,m,d],h,cell)
    return dict(x,genitive=genitive,context=context,plural=plural,prefix=prefix,pp=pp,quoted=quoted,attribute=attribute,alternative=alt)
