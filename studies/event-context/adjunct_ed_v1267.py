"""Encode a bounded optional noun adjunct. Only role vectors, no spans in output.
Scope of the modifier may be unknown. Strict mode demands a predicted attachment.
Keep contextual and prior object components in a separate diagnostic branch."""
import numpy as np
from morph_ed_v1094 import TARGET
from signed_ed_v1107 import neighbours,features
from edges_ed_v1254 import detect
def attach(stem,t,cut,new,extra,pkt,audit,rel,parent,classes,g,save,guard,B,load):
    h=audit['h'];o=t['o'];n=len(h)
    tags=np.asarray(g['tags'])[t['g']]
    mark=np.array([1+TARGET.index(k) if k in TARGET else 0 for k in g['tags']])[t['g']]
    u=h[:,3];s=neighbours(mark,o)
    X=features(dict(t,mark=mark),o,s,u,B)
    missing=detect(t['p'][u],t['pw'][u],np.r_[np.unpackbits(load(1254,'edges')['bits']).astype(bool),True],guard)
    assert X.shape==(n,594) and np.isfinite(X).all()
    site=np.full((n,3),-1,'i')
    role=np.zeros(n,'i1')
    strict=np.zeros(n,bool)
    owner=np.repeat(np.arange(len(cut)-1),np.diff(cut))
    used=set(h[:,1:].ravel())
    for i,(doc,sub,v,obj)in enumerate(h):
        if i%200==0:guard()
        c=obj+1
        if not sub<v<obj or c>=o[doc+1] or tags[c] not in ('IN','TO'):continue
        if c+1>=o[doc+1]:continue
        a=c+1 if tags[c+1]=='DT' else -1
        w=c+1+int(a>=0)
        if w>=o[doc+1] or owner[w]!=owner[v] or tags[w] not in ('NN','NNS','NNP','NNPS','PRP'):continue
        if any(j in used for j in range(c,w+1)):continue
        lo,hi=pkt['offset'][i:i+2]
        if np.isin(audit['site'][lo:hi],np.arange(c,w+1)).any():continue
        site[i]=c,a,w
        host=parent[w]+o[doc] if parent[w]>=0 else -1
        role[i]=1 if host==v else 2 if host==obj else 0
        strict[i]=role[i]!=0 and classes[rel[w]].split(':')[0]in ('obl','nmod') and parent[c]==w-o[doc] and classes[rel[c]]=='case'
    live=site>=0
    P=np.zeros((n,3,241),'f');backup=np.zeros((n,3,192),'f')
    P[live]=new[site[live],:241];backup[live]=extra[site[live]]
    assert np.all(live[:,0]==live[:,2]) and not (strict&~live[:,0]).any()
    save(stem+'_scene',X=X,missing=missing,role=role,strict=strict,live=live,P=P,backup=backup)
    audit.update(adj=site,rel=rel,parent=parent)
