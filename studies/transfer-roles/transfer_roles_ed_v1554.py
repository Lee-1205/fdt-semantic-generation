"""Projected transfer predicates in reported clauses. Numeric packet only.
This experimental grammar abstains outside a restricted transitive construction.
"""
import numpy as np
from link_ed_v1463 import Evidence
from morph_ed_v1094 import propose

def extract(lines,graph,links,read,load,tick):
    a=Evidence(graph,read(1144,'classes'))
    g=read(1094,'grammar')
    tags=np.asarray(g['tags'])[a.g]
    end=set(read(1477,'temporal'))
    terms=[w for line in lines for w in line]
    raw=[s.lower() for s in terms]
    ix={s:i for i,s in enumerate(read(1096,'roots'))}
    namekeys={s:i for i,s in enumerate(read(1553,'keys'))}
    v=dict(load(1528,'vectors'));namebank=dict(load(1553,'names'))
    typ=dict(load(1552,'channels'))
    # Slots are reporter, report predicate, subordinator, origin, destination,
    # transaction predicate, theme, amount, time. No lexical addresses leave E.
    n=len(lines)
    R=np.zeros((n,9,192),'f');extra=np.zeros((n,9),'?')
    active=np.zeros(n,'?');style=np.zeros((n,4),'i1')
    pred=np.zeros((n,192),'f');topic=np.zeros_like(pred)
    flags=np.zeros((n,7),'?');score=np.zeros((n,4),'f')
    counts=np.bincount(a.s[links['rows'][:,0]],minlength=n)
    for h,(u,p,k,s,q,r) in enumerate(links['rows']):
        if h%128==0:tick()
        i=a.s[u]
        if counts[i]!=1 or u!=a.lb[u] or p!=u+1 or k!=p+1:continue
        stop=a.ub[u]
        if raw[stop-1] in ('.','!'):stop-=1
        if stop<=r or raw[k]!='that':continue
        # The report verb and all other content are represented, even when the
        # narrow grammar knows a token's syntactic function.
        pkey=propose(raw[p],'VBD',g)
        if pkey not in ix or tags[p]!='VBD':continue
        flags[i,0]=True
        date=stop-1 if raw[stop-1] in end else -1
        if date>=0:stop-=1
        passive=(s+1<q and raw[s+1] in ('was','were') and
                 a.rel['nsubj:pass'][s]+a.rel['aux:pass'][s+1]>.10 and
                 a.rel['ccomp'][q]>.03)
        if not passive and not links['select'][h]:continue
        flags[i,1]=True
        if passive:
            if s!=k+2 or tags[k+1] not in ('CD','DT') or tags[s] not in ('NNS','NN'):continue
            if (q!=s+2 and not(q==s+3 and raw[s+2]=='not')) or (stop-q-1) not in (2,4):continue
            post={raw[j]:j+1 for j in range(q+1,stop,2)}
            if len(post)*2!=stop-q-1 or 'by' not in post:continue
            act=post.pop('by');other=-1;prep=None
            if post:prep,other=next(iter(post.items()))
            item=s;deny=q==s+3;order=2 if raw[q+1]=='by' else 3
            mode='VBN'
        else:
            if s!=k+1 or tags[r] not in ('NN','NNS') or tags[r-1]not in ('CD','DT'):continue
            if q!=s+1 and not (q==s+3 and raw[s+1:s+3]==['did','not']):continue
            deny=q==s+3;mode='VB' if deny else 'VBD'
            act=s;item=r;other=-1;prep=None
            if r==q+3 and stop==r+1:order=1;other=q+1
            elif r==q+2 and stop in (r+1,r+3):
                order=0
                if stop==r+3:other=r+2;prep=raw[r+1]
            else:continue
        flags[i,2]=True
        if prep is not None and prep not in ('from','to'):continue
        if any(not (terms[j].istitle() or tags[j]in ('NNP','PRP'))for j in (u,act,other) if j>=0):continue
        verb=propose(raw[q],mode,g)
        if verb not in ix or 'v'not in g['known'].get(verb,[]):continue
        vi=ix[verb]
        # No family-specific roles. Infer direction from independent usage.
        bias=typ['direction'][vi]
        exp=1 if prep=='from' else -1 if prep=='to' or order==1 else 0
        score[i]=[bias,exp,a.rel['ccomp'][q],a.rel['nsubj:pass'][s]]
        flags[i,3]=True
        if abs(bias)<.2 or (exp!=0 and bias*exp<0):continue
        incoming=bias>0
        origin,dest=(other,act) if incoming else (act,other)
        flags[i,4]=True
        style[i]=[incoming,order,deny,tags[item]=='NNS']
        fields=[u,p,k,origin,dest,q,item,item-1,date]
        for j,z in enumerate(fields):
            if z<0:continue
            key=pkey if j==1 else verb if j==5 else propose(raw[z],tags[z],g) if j==6 else raw[z]
            if key in ix:R[i,j]=v['residual'][ix[key]]
            elif j in (0,3,4) and key in namekeys and namebank['ok'][namekeys[key]]:
                R[i,j]=namebank['left'][namekeys[key]]
                extra[i,j]=True
        topic[i]=typ['prior'][vi]
        pred[i]=v['prior'][vi]
        flags[i,5]=all(R[i,j].any()for j,slot in enumerate(fields)if slot>=0)
        flags[i,6]=True;active[i]=flags[i,5]
    tick()
    message=dict(roles=R,names=extra,style=style,valid=active)
    return message,dict(pred=pred,topic=topic,flags=flags,score=score)
