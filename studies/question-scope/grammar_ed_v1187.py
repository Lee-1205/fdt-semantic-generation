"""V1187. Grammar for unknown forms. Frozen shared anchor and role weights.
Full packets re-encoded when a tag changes the inferred root. No answer data."""
import numpy as np
import torch
from unseen_ed_v1185 import features,infer
from argument_ed_v1175 import adjust
from morph_ed_v1094 import Analyzer,propose
from lexical_ed_v1166 import lookup,boundaries
from residual_ed_v1165 import project
from event_ed_v1115 import states,language
from pool_ed_v1139 import family
from packet_ed_v1150 import packets
from read_ed_v1147 import binding
from order_ed_v1155 import encode_modes,polarity
from model_ed_v1146 import predict
from combine_ed_v1097 import packet
from components_ed_v1096 import unit

def encode(lines,grammar,q,index,guard,tags):
    o=np.r_[0,np.cumsum(list(map(len,lines)))]
    roots=[index.get(w,-1)for w in family(lines,tags,grammar,guard)]
    fam=np.array(roots,'i')
    ctx=packet(q,fam,o,guard)
    z=dict(o=o,g=np.array(tags,'i1'))
    for k in ('p','c'):
        z[k]=np.empty((len(roots),24),'i2');z[k+'w']=np.empty((len(roots),24),'f2')
    for i in range(0,len(roots),1024):
        guard()
        u=slice(i,i+1024);size=len(ctx[u])
        P=q['soft'][fam[u]].copy();P[fam[u]<0]=0
        # Preserve the input statistics; round only after 64-bit cosine projection.
        C=unit(np.maximum(unit(ctx[u].astype('d'))@unit(q['D'][:,96:].astype('d')).T-.12,0.))
        for k,a in [('p',P),('c',C)]:
            ix=np.argpartition(-a,23,axis=1)[:,:24]
            ix.sort(axis=1)
            mass=np.take_along_axis(a,ix,axis=1)
            z[k][u]=np.where(mass>0,ix,0)
            z[k+'w'][u]=mass
    return z
def correct(lines,g,bank,basis,W,guard):
    parser=Analyzer(g)
    base=[]
    for i,s in enumerate(lines):
        if i%128==0:guard()
        base.extend(parser.tags.index(t) for _,t in parser.parse(s))
    o=np.r_[0,np.cumsum(list(map(len,lines)))]
    x,guess,idx,raw=features(g,lines,lambda w:w.isalpha() and w.lower()not in g['seen'],(basis,bank['D'],bank['soft']),guard)
    loc=o[idx[:,0]]+idx[:,1]
    tag=np.asarray(base,'i1')
    assert np.array_equal(tag[loc],guess)
    out={'base':tag}
    for key in ('shape','fuzzy'):
        q=tag.copy()
        q[loc]=infer(x[:,:len(W[key])],guess,W[key],0.)[0]
        out[key]=q
    return out,loc

@torch.inference_mode()
def forward(net,g,X,o,tags,guard):
    # Directly evaluate only the retained clause fragments, with all singleton
    # boundaries masked as in V1167. The contextual features still see the sentence.
    cut,rows=boundaries(tags,o,g)
    split=np.bincount(rows)[rows]>1
    lengths=np.diff(cut)
    active=np.flatnonzero(lengths>1)
    ids=active[np.argsort(lengths[active],kind='stable')]
    assert lengths.max()<=512
    result={};calls=0
    chunks=[ids[lengths[ids]<=64],ids[(lengths[ids]>64)&(lengths[ids]<=180)],ids[lengths[ids]>180]]
    for sel in [a[j:j+k]for a,k in zip(chunks,(64,12,2))for j in range(0,len(a),k)]:
        guard()
        size=lengths[sel]
        mask=np.arange(max(size))[None,:]<size[:,None]
        ix=np.concatenate([np.arange(cut[v],cut[v+1])for v in sel])
        data=np.zeros((*mask.shape,337),'f');data[mask]=X[ix]
        m=torch.from_numpy(mask);calls+=1
        r=predict(net(torch.from_numpy(data),m),m)
        bias=np.repeat(cut[sel]-o[rows[sel]],size)
        for k,Y in r.items():
            w=Y.numpy();assert np.isfinite(w).all()
            if k not in result:result[k]=np.zeros((len(X),)+w.shape[1:],dtype=w.dtype)
            if k=='indices':w=w+bias[:,None,None]
            if k=='parent':w=np.where(w<0,-1,w+bias)
            result[k][ix]=w
    cc=cut[:-1][lengths==1]
    result['logit'][cc]=-100;result['parent'][cc]=-1
    # Don't admit 2-token fragments, even at an anomalous logit.
    pair=cut[:-1][lengths==2];result['logit'][np.r_[pair,pair+1]]=-100
    return result,cut,rows,calls

def make(lines,tags,net,g,index,bank,load,read,guard,limit):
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
    b,cut,rows,calls=forward(net,g,X,o,tags,limit)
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
