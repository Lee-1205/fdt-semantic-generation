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
    # Extend to preposed obliques and postnominal copular relatives.
    # Require the predicted grammar, a complete nominal and a single clause.
    for i,(doc,sub,v,obj)in enumerate(h):
        if site[i,0]>=0 or not sub<v<obj:continue
        L,R=o[doc:doc+2]
        nouns=('NN','NNS','NNP','NNPS','PRP')
        relcl=(obj+3<R and tags[obj+1] in ('WP','WDT') and tags[obj+2]in ('VBP','VBZ')
               and classes[rel[obj+1]]=='nsubj' and classes[rel[obj+2]]=='cop')
        if relcl:
            c=obj+3
            if tags[c] not in ('IN','TO') or c+1>=R:continue
            a=c+1 if tags[c+1]=='DT' else -1
            w=c+1+int(a>=0)
            if w>=R or tags[w]not in nouns:continue
            r=2
        else:
            b=sub
            while b>L and tags[b-1]in ('DT','JJ','CD','PRP$'):b-=1
            if b<=L or tags[b-1]!=',':continue
            w=b-2
            if w<=L or tags[w]not in nouns:continue
            a=w-1 if tags[w-1]=='DT' else -1
            c=w-1-int(a>=0)
            if c<L or tags[c]not in ('IN','TO'):continue
            r=1
        if owner[c]!=owner[v] or owner[w]!=owner[v] or any(k in used for k in range(c,w+1)):continue
        lo,hi=pkt['offset'][i:i+2]
        if np.isin(audit['site'][lo:hi],np.arange(c,w+1)).any():continue
        site[i]=c,a,w
        role[i]=r
        strict[i]=classes[rel[c]]=='case'
    live=site>=0
    P=np.zeros((n,3,241),'f');backup=np.zeros((n,3,192),'f')
    P[live]=new[site[live],:241];backup[live]=extra[site[live]]
    assert np.all(live[:,0]==live[:,2]) and not (strict&~live[:,0]).any()
    save(stem+'_scene',X=X,missing=missing,role=role,strict=strict,live=live,P=P,backup=backup)
    audit.update(adj=site,rel=rel,parent=parent)

def support(b,cut,o,tags,g):
    # Keep a lower-scoring transitive event when a modal and BOTH argument
    # pointers agree with the local nominal spans. No word-specific exemptions.
    label=np.asarray(g['tags'])[tags]
    yes=np.zeros(len(tags),bool)
    sid=np.repeat(np.arange(len(o)-1),np.diff(o))
    seg=np.repeat(np.arange(len(cut)-1),np.diff(cut))
    for v in np.flatnonzero(label=='VB'):
        s=v-1
        while s>=0 and label[s]=='RB':s-=1
        if s<1 or label[s]!='MD' or label[s-1]not in ('NN','NNP','NNS','NNPS','PRP'):continue
        w=v+1
        while w<len(tags) and label[w]in ('DT','CD','JJ','PRP$'):w+=1
        if w>=len(tags) or label[w]not in ('NN','NNS','NNP','NNPS','PRP') or seg[s-1]!=seg[w]:continue
        if np.array_equal(b['indices'][v,:,0]+o[sid[v]],[s-1,w]):yes[v]=True
    return yes
def nominal_head(lines,o,selected,g):
    fixed=selected.copy()
    tag=np.asarray(g['tags'])[selected]
    for i,line in enumerate(lines):
        for j in range(1,len(line)-1):
            k=o[i]+j
            if tag[k]=='JJ' and tag[k-1]=='DT' and tag[k+1]in ('.',',','WP','WDT'):
                types=g['known'].get(line[j].lower(),[])
                if 'n'in types:fixed[k]=g['tags'].index('NN')
    return fixed
