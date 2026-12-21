"""Local constraints on relations to an independently predicted governor.
Split finite and nonfinite negation scopes in the numeric output."""
from auxiliary_ed_v1317 import flat
def correct_chains(lines,h,o,cut,tags,g,classes,rel,parent,linker):
    aux=classes.index('aux')
    pos=np.asarray(g['tags'])[tags]
    owner=np.repeat(np.arange(len(cut)-1),np.diff(cut))
    allow=linker['allow']
    for row,sub,v,obj in h:
        if sub>=v:continue
        for j in range(max(sub+1,v-4),v):
            if owner[j]!=owner[v]or parent[j]!=v-o[row]:continue
            if pos[j] not in ('VBP','VBZ','VBD','MD')or not all(t=='RB' for t in pos[j+1:v]):continue
            if flat(lines[row][j-o[row]])+'|'+pos[v]in allow:
                rel[j]=aux
        # English finite chains precede a lexical predicate. A coordinator, subject
        # or new subordinate clause blocks importing a second finite verb from its right.
        for j in np.flatnonzero((rel[v+1:o[row+1]]==aux)&(parent[v+1:o[row+1]]==v-o[row]))+v+1:
            if np.isin(pos[v+1:j],['CC','IN','PRP','WDT','WP',',',':']).any() or j>obj:
                rel[j]=classes.index('dep') if 'dep'in classes else classes.index('conj')
def neg_scope(z,a):
    # Categorical attachment to an auxiliary, no absolute word offset.
    level=np.zeros(len(z['kind']),'i1')
    for i,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
        if z['modes'][i,0]:continue
        ids=a['site'][l:r];k=z['kind'][l:r]
        chain=ids[k==13]
        if len(chain)<2:continue
        for j in np.flatnonzero((k==15)&z['neg'][l:r]):
            if ids[j]<ids[1] and not z['scope'][l+j]:
                level[l+j]=1+int((chain<ids[j]).sum())
    return level
from semantic_ed_v1219 import link,scope
from extended_ed_v1289 import attach,support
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
    supported=support(b,cut,o,tags,g)
    rule['trusted'] |= supported
    # Independent evidence from both argument heads and their governors.
    # When the finite root has exactly one subject and one object and both
    # predicted arcs agree, do not veto the event on its corpus prior alone.
    finite=np.isin(np.asarray(g['tags'])[tags],['VBD','VBP','VBZ'])
    closed=finite & (F[:,15]>0)&(F[:,17]>0)&(F[:,8]>0)&(F[:,9]>0)&(F[:,28]>0)&(F[:,29]>0)
    # Restrict rescues to an isolated clause without competing predicates.
    PRED=np.asarray(g['tags'])[tags]
    blocked=np.isin(PRED,['IN','TO','MD','CC','WRB','WP','WDT','WP$','VBG','VBN','VB'])
    sizes=np.diff(o)
    clause=np.repeat(np.arange(len(sizes)),sizes)
    veto=(np.bincount(clause,weights=blocked)!=0)|(np.bincount(clause,weights=finite)!=1)
    # A root label with an explicit parent contradicts the tree invariant.
    # Accept the directed edge only if the governor chose that dependent
    # as its subject, there is no competing subject, and the object edge
    # is separately supported. Do not manufacture or move role indices.
    at=np.arange(len(tags));origin=o[clause]
    sub=b['indices'][:,0,0]+origin
    defect=(b['rel'][sub]==classes.index('root')) & (b['parent'][sub]==at-origin)
    repair=defect & (F[:,11]>0)&(F[:,13]>0)&(F[:,8]>0)&(F[:,9]>0)&(F[:,28]>0)&(F[:,29]>0)
    repair &= (np.bincount(clause,weights=(b['rel']==classes.index('nsubj')))[clause]==0)
    repair &= finite & np.isin(PRED[sub],['NNP','PRP','NN','NNPS','NNS']) & ~veto[clause]
    closed |= repair
    closed &= ~veto[clause]
    recovered=closed&~rule['trusted']
    rule['trusted'] |= closed
    save(name+'_scores',o=o,cut=cut,recovered=recovered,defect=repair,supported=supported,t=tags,old=b['logit'],natural=logits,mixed=mix,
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
        correct_chains(lines,h,o,cut,tags,g,classes,rel,parent,read(1325,'link'))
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
        attach(stem,t,cut,new,extra,pkt,audit,rel,parent,classes,g,save,guard,B,load)
        save(stem+'_packet',**pkt);save(stem+'_audit',**audit)
        out[arm]=memo[flag.tobytes()]=stem
    return out,calls
