"""V1219. Source grammar guard and local attachment. No panel, word ID or labels."""
import numpy as np

def retag(words,tags,o,g,guard):
    lbl=g['tags'];out=tags.copy()
    for i,x in enumerate(words):
        if i%100==0:guard()
        seq=[lbl[t]for t in tags[o[i]:o[i+1]]]
        for j,(u,t)in enumerate(zip(x,seq,strict=True)):
            if not 0<j<len(x)-1:continue
            pr=seq[j-1];nxt=seq[j+1]
            f=g['seen'].get(u.lower())
            if t=='VB' and nxt=='VB' and f and f[lbl.index('RB')]>=max(4,.9*sum(f)) and pr=='RB':
                out[o[i]+j]=lbl.index('RB')
            elif not f and u.isalpha() and u.istitle() and t in ('VBN','JJ','VBD'):
                if (nxt=='MD' and pr=='RB') or (pr=='VB' and nxt in ('NN','RB','.')and 'MD'in seq[max(0,j-5):j]):
                    out[o[i]+j]=lbl.index('NNP')
    return out

def link(h,o,boundary,tags,g,classes,rel,parent):
    # Only locally ambiguous particles between a modal subject and its base verb
    # or between that verb and a determiner. Disallow crossing clause boundaries.
    core=set(h[:,1:].ravel())
    lbl=g['tags']
    for i,a,v,b in h:
        if not a<v<b or lbl[tags[v]]!='VB':continue
        start=boundary[np.searchsorted(boundary,a,side='right')-1]
        if not any(lbl[tags[j]]=='MD' for j in range(max(start,a-1),v)):continue
        cand=[]
        if v-a<=5 and all(lbl[tags[j]]in ('MD','RB') for j in range(a+1,v)):
            cand.extend(j for j in range(a+1,v) if lbl[tags[j]]=='RB')
        if b==v+3 and lbl[tags[v+1]]=='RB'and lbl[tags[v+2]]=='DT':cand.append(v+1)
        if a==start+1 and lbl[tags[start]]=='RB' and a+1<v and lbl[tags[a+1]]=='MD':cand.append(start)
        for j in cand:
            if j in core:continue
            rel[j]=classes.index('advmod');parent[j]=v-o[i]

def scope(z,site,g):
    # Logical interpretation hypothesis. No absolute index leaves this function.
    # 1 interrogative, 2 neg scopes over modifier, 3 modifier scopes over neg,
    # 4 VP modifier, 5 pre-object focus, 6 pre-subject focus.
    typ=z['kind'];neg=z['neg'];G=z['P'][:,192:].argmax(1)
    labels=g['tags'];scope=np.zeros(len(site),'i1')
    for i,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
        a,v,b=site[l:l+3];k=typ[l:r];u=site[l:r]
        if not a<v<b:continue
        modal=[p for p in range(3,len(k))if k[p]==13 and labels[G[l+p]]=='MD']
        if len(modal)!=1 or np.sum(k==13)!=1:continue
        m=modal[0]
        before=[p for p in range(3,len(k))if k[p]==15]
        wh=[p for p in before if labels[G[l+p]]=='WRB'and u[p]<u[m]<a]
        middle=[p for p in before if max(a,u[m])<u[p]<v]
        negative=[p for p in middle if neg[l+p]]
        adv=[p for p in middle if not neg[l+p]and labels[G[l+p]]=='RB']
        if len(middle)==len(negative)+len(adv) and len(negative)<=1 and len(adv)==1 and len(wh)<=1 and len(before)==len(wh)+len(middle):
            if wh:scope[l+wh[0]]=1
            p=adv[0]
            scope[l+p]=4 if not negative else (2 if u[negative[0]]<u[p]else 3)
        if a<u[m]<v and len(before)==1 and u[before[0]]<a and not neg[l+before[0]]and labels[G[l+before[0]]]=='RB':
            scope[l+before[0]]=6
        for j in range(3,len(k)):
            if k[j]==16 and labels[G[l+j]]=='RB' and v<u[j]<b and not neg[l+j] and any(k[x]==21 and u[j]<u[x]<b for x in range(3,len(k))):
                scope[l+j]=5
    return scope

"""Run binding once per distinct grammar condition, then compare detection policies."""
from evidence_ed_v1204 import evidence
from grammar_ed_v1187 import encode,forward,family,lookup,project,states,language,binding,packets,adjust
import numpy as np
def compare(name,arms,models,save,lines,tags,net,g,index,bank,load,read,guard,limit):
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
    F=evidence(b,cut,o,tags,X,g,read(1144,'classes'),learn)
    assert np.isfinite(F).all()
    oldbit=b['logit']>=np.log(3)
    ok=np.repeat(np.diff(cut)>=3,np.diff(cut))
    a,beta=[models[u]for u in ('natural','mixed')]
    logits=F@a[1:]+a[0];mix=F@beta[1:]+beta[0]
    assert F[:,15].sum()>0
    # A proposal must line up in both directions and be a predicted verb.
    # For proposals without auxiliary support demand stronger evidence.
    consensus=(F[:,15]>0)&((F[:,18]>0)|(mix>=np.log(19)))
    rule=dict(base=oldbit,syntax=oldbit,natural=oldbit|(logits>=0),mixed=oldbit|(mix>=0),
              trusted=oldbit|((mix>=0)&consensus))
    save(name+'_scores',o=o,cut=cut,t=tags,old=b['logit'],natural=logits,mixed=mix,
         consensus=consensus,ok=ok,aux=F[:,18]>0,agree=F[:,15]>0)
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


    memo={};out={}
    for arm in arms:
        flag=rule[arm]&ok
        if flag.tobytes()in memo:
            out[arm]=memo[flag.tobytes()];continue
        y=dict(b,logit=np.where(flag,2.,-2.))
        h=binding(y,o);owner=np.repeat(np.arange(len(cut)-1),np.diff(cut))
        assert (owner[h[:,1:]]==owner[h[:,2:3]]).all()
        rel=y['rel'].copy();parent=y['parent'].copy()
        core=set(h[:,1:].ravel())
        for s0,sub,v,obj in h:
            c=obj+1
            if c>=o[s0+1] or c in core or not marked[c] or v>=obj or owner[c]!=owner[v]:continue
            parent[c]=v-o[s0];rel[c]=classes.index('obl:unmarked')
        link(h,o,cut,tags,g,classes,rel,parent)
        off,k,site=packets(h,o,parent,rel,classes)
        assert np.all(owner[site]==np.repeat(owner[h[:,2]],np.diff(off)))

        h2,at,z,info=adjust(h,off,k,site,new,old,cut,dict(load(1174,'cues')),g,learn,guard)
        # A contracted negative can occur before the subject; preserve the grammatical
        # distinction even when two forms share the same fuzzy lexical coordinates.
        clitic=np.array([w in ("n't","n\u2019t")for w in flat],bool)
        pkt=dict(**z,P=new[at,:241],backup=extra[at],clitic=clitic[at])
        audit=dict(h=h2,site=at,o=o,cuts=cut,tags=tags)
        stem=name+'_'+arm
        from valency_ed_v1209 import check,subset
        drop=check(pkt,dict(load(1210,'numeric')),guard)[-1]
        keep=np.repeat(~drop,np.diff(pkt['offset']))
        audit['site']=at[keep];audit['h']=h2[~drop]
        pkt=subset(pkt,drop)
        pkt['scope']=scope(pkt,audit['site'],g)
        save(stem+'_packet',**pkt);save(stem+'_audit',**audit)
        out[arm]=memo[flag.tobytes()]=stem
    return out,calls