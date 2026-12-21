"""Bounded, single-event recovery from converging syntax and past paradigm.
Inputs are per-token predictions, grammatical operators and lexical evidence
already encoded for that token. No comparison sentence or role label."""
from modifier_ed_v1690 import joint

def recover(tags, rel, fn, avail, op, nominal, strong, allow, attested, invariant):
    reject=(None, {}, 0, 0)
    end=len(fn)-int(bool(fn) and fn[-1]=='time')
    if end<4 or not (len(fn)==len(tags)==len(rel)==len(invariant)):return reject
    if any(t in ('CC','MD','WDT','WP','WRB') for t in tags):return reject
    if any(k in ('advcl','ccomp','xcomp','parataxis','conj') for k in rel):return reject
    if sum(k=='root' for k in rel)!=1:return reject
    # Enforce a single determiner + [amount] + noun, no implicit adjuncts.
    if fn[end-2]=='by':
        v=end-3
        if v<3 or not invariant[v] or not avail[v,0]:return reject
        aux=v-1-int(fn[v-1]=='not')
        if aux not in (2,3) or fn[aux] not in ('was','were'):return reject
        if tags[aux]!='VBD' or rel[aux]!='aux:pass':return reject
        if tags[v] not in ('VB','VBP') or rel[v]!='root':return reject
        if tags[end-2]!='IN' or rel[end-2]!='case':return reject
        if rel[end-1] not in ('obl','obl:agent') or tags[end-1] not in ('NN','NNP','PRP'):return reject
        if rel[aux-1] not in ('nsubj','nsubj:pass'):return reject
        a=end-1;det=0;b=aux-1;route=2
    elif fn[1]=='do':
        if end not in (6,7) or fn[2:5]!=['not','','article']:return reject
        if tags[1:3]!=['VBD','RB'] or rel[1]!='aux':return reject
        if rel[0]!='nsubj' or rel[3]!='root' or not attested[3] or not avail[3,0]:return reject
        if tags[3] not in ('VBG','VBN','NN','VBD'):return reject
        if not strong[0,0] or rel[end-1] not in ('obj','compound'):return reject
        a=0;v=3;det=4;b=end-1;route=3
    else:
        if end not in (4,5) or fn[:3]!=['','','article']:return reject
        if not invariant[1] or not avail[1,0] or rel[1]!='root' or tags[1] not in ('VB','VBP','VBN'):return reject
        # A false adverb can only become the agent with independent name evidence.
        if not strong[0,0] or not avail[0,0] or not nominal[0]:return reject
        if (tags[0],rel[0])!=('RB','advmod') or rel[end-1]!='obj':return reject
        a=0;v=1;det=2;b=end-1;route=1
    if fn[det]!='article' or tags[det]!='DT' or fn[b] or fn[a] or fn[v]:return reject
    if b==det+2:
        if not op[b-1,5] or not avail[b,2] or tags[b] not in ('NNS','NNPS'):return reject
    elif b==det+1:
        if tags[b] not in ('NN','NNP') or not nominal[b] or not avail[b,0]:return reject
    else:return reject
    p=list(tags);r=list(rel)
    p[v]=('VBD','VBN','VB')[route-1]
    if route==1:p[a]='NNP';r[a]='nsubj'
    if route==3:r[b]='obj'
    frame,edits,_=joint(p,r,fn,avail,op,nominal,strong,True,True,allow)
    if frame is None:return reject
    if (frame.actor,frame.predicate,frame.patient,frame.determiner)!=(a,v,b,det):return reject
    if frame.passive!=(route==2) or frame.negative!=bool(op[:,3].sum()):return reject
    if frame.plural!=(b==det+2) or (frame.number>=0)!=frame.plural:return reject
    if frame.passive and (fn[aux]=='were')!=frame.plural:return reject
    edits[v]=0
    if route==1:edits[a]=0
    if frame.plural:edits[b]=2
    count=sum((t,k)!=(u,h)for t,k,u,h in zip(tags,rel,p,r))
    return frame,edits,count,route
