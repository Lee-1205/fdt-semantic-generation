"""V1196. Causal assay of nominal identity in binding. Local copy of V1187 make with one intervention."""
from grammar_ed_v1187 import encode,forward,family,lookup,project,states,language,binding,packets,adjust
import numpy as np
def view(mask_name,lines,tags,net,g,index,bank,load,read,guard,limit):
    t=encode(lines,g,bank,index,guard,tags)
    o=t['o'];B=bank['D'];X=language(states(t,B,guard))
    code=dict(load(1165,'codes'));M=load(1166,'adjunct')['W']
    alias={(w,t):index[k]for w,t,k,n in read(1150,'aliases')}
    learn=dict(load(1155,'learned'));classes=read(1144,'classes')['rel']
    extra=np.zeros((len(X),192),'f')
    ps=load(1140,'pool')['P'];added={w:i for i,w in enumerate(read(1140,'keys'))}
    for j,w in enumerate(family(lines,tags,g,guard)):
        if w in added and not X[j,:192].any():extra[j]=ps[added[w]]
    P=lookup(lines,tags,g,index,code,B,guard)
    assert np.array_equal((P!=0).any(1),(X[:,:192]!=0).any(1))
    # P stays available for realization. Restrict ablation to role scores.
    x=X.copy()
    if mask_name:
        j=np.asarray([w.istitle() and w.lower()not in g['seen']for s in lines for w in s])
        x[j,:192]=0
        assert np.array_equal(x[:,192:],X[:,192:])
    b,cut,rows,calls=forward(net,g,x,o,tags,limit)
    marked=(X[:,:192]@M.T).max(1)>.99
    flat=[w.lower()for s0 in lines for w in s0]
    old=X.copy()
    new=old.copy();new[:,:192]=P
    ids=[(j,alias[w,int(tags[j])]) for j,w in enumerate(flat) if (w,int(tags[j]))in alias and not P[j].any()and not extra[j].any()]
    if ids:
        at,idx=map(np.array,zip(*ids))
        new[at,:192]=project(code['address'][idx],code['mass'][idx],B,guard)
        with load(1096,'model')as f:soft=f['soft'][idx]
        addr=np.argpartition(-soft,23,axis=1)[:,:24];addr.sort(axis=1)
        old[at,:192]=project(addr,np.take_along_axis(soft,addr,1).astype('f2'),B,guard)


    y=b
    h=binding(y,o);owner=np.repeat(np.arange(len(cut)-1),np.diff(cut))
    assert (owner[h[:,1:]]==owner[h[:,2:3]]).all()
    rel=y['rel'].copy();parent=y['parent'].copy()
    core=set(h[:,1:].ravel())
    for s0,sub,v,obj in h:
        c=obj+1
        if c>=o[s0+1] or c in core or not marked[c] or v>=obj or owner[c]!=owner[v]:continue
        parent[c]=v-o[s0];rel[c]=classes.index('obl:unmarked')
    off,k,site=packets(h,o,parent,rel,classes)
    assert np.all(owner[site]==np.repeat(owner[h[:,2]],np.diff(off)))

    h2,at,z,info=adjust(h,off,k,site,new,old,cut,dict(load(1174,'cues')),g,learn,guard)
    # A contracted negative can occur before the subject; preserve the grammatical
    # distinction even when two forms share the same fuzzy lexical coordinates.
    clitic=np.array([w in ("n't","n\u2019t")for w in flat],bool)
    pkt=dict(**z,P=new[at,:241],backup=extra[at],clitic=clitic[at])
    audit=dict(h=h2,site=at,o=o,cuts=cut,tags=tags,logit=b['logit'],rel=b['rel'],parent=b['parent'])
    return pkt,audit,calls,info
