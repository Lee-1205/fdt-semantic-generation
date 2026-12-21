"""Recover a missing nominal at a unique argument site, never infer spelling from context."""
from modifier_ed_v1690 import joint
def resolve(tags,rel,fn,avail,op,nominal,strong,allow,fixed,possible,vote):
    empty=None,{},0,0
    end=len(fn)-int(fn[-1]=='time')
    if end<4 or end>8 or any(k in ('CC','MD','WDT','WRB','WP') for k in tags):return empty
    if any(k in ('ccomp','conj','parataxis','advcl') for k in rel):return empty
    p=list(tags);r=list(rel)
    passive=fn[end-2]=='by'
    if passive:
        v=end-3;aux=v-1-int(fn[v-1]=='not');a=end-1;b=aux-1
        if aux not in (2,3) or fn[0]!='article' or fn[aux]not in ('was','were'):return empty
        if rel[aux]!='aux:pass' or rel[b]not in ('nsubj','nsubj:pass') or rel[v]!='root':return empty
        if tags[end-2]!='IN' or rel[end-2]!='case':return empty
        if tags[v]not in ('VBN','VBD','VB') or not (avail[v,1] or fixed[v]):return empty
        det=0
    else:
        v=1;a=0;b=end-1;det=2
        if end not in (4,5) or fn[det]!='article' or rel[b]!='obj' or rel[det]!='det':return empty
        if not(fixed[v] or (avail[v,1] and strong[v,1])):return empty
        if tags[v]not in ('VBN','VBD','VB','VBP'):return empty
        if rel[v]!='root' and not (rel[a]=='root' and rel[v]=='xcomp'):return empty
    if not possible[a] or fn[a] or (op[a].any()) or not vote[a]:return empty
    if b==det+2:
        if not op[b-1,5] or not avail[b,2] or tags[b]not in ('NNPS','NNS'):return empty
    elif b!=det+1 or not nominal[b] or not avail[b,0] or tags[b]not in ('NNP','NN'):return empty
    p[a]='NNP';r[a]='obl:agent' if passive else 'nsubj'
    p[v]='VBN' if passive else 'VBD';r[v]='root'
    f,c,d=joint(p,r,fn,avail,op,nominal,strong,True,True,allow)
    if not f or (f.actor,f.patient,f.predicate,f.determiner)!=(a,b,v,det):return empty
    if f.passive!=passive or f.negative!=bool(op[:,3].sum()) or f.plural!=(b==det+2):return empty
    if passive and (fn[aux]=='were')!=f.plural:return empty
    if fixed[v]:c[v]=0
    else:c[v]=1
    if f.plural:c[b]=2
    return f,c,d+1,6 if passive else 5
