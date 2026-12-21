"""Require independent evidence at both endpoints and the predicate.
No use of case names, donor events or emitted word strings."""
from joint_ed_v1612 import joint
from fuzzy_ed_v1620 import rescue as first

def rescue(tags,roles,fn,avail,op,nominal,strong,votes):
    frame=first(tags,roles,fn,avail,op,nominal,strong,votes)
    if frame[0] is not None:return frame
    end=len(tags)-int(bool(tags) and fn[-1]=='time')
    if end not in (3,5) or any(fn[i] for i in [0,end-1]):return frame
    neg=end==5
    if neg and (fn[1:3]!=['do','not'] or tags[1]!='VBD'):return frame
    if op[:end,[0,1,2,4,5]].sum()!=int(neg):return frame
    b=end-1;v=b-1
    if fn[v] or not avail[v,int(not neg)] or votes[v,int(not neg),2]<6:return frame
    if not all(avail[j,0] and nominal[j] and votes[j,0,0]>=6 for j in (0,b)):return frame
    if any(t in ('CC','WDT','MD','WP','WRB') for t in tags):return frame
    # Rebuild the three-slot dependency hypothesis. Require a full parse,
    # and force the chosen fuzzy readings into the packet even after an early return.
    t=list(tags);r=list(roles)
    t[0]=t[b]='NNP';t[v]='VB' if neg else 'VBD'
    r[0],r[v],r[b]='nsubj','root','obj'
    f,_,_=joint(t,r,fn,avail,op,nominal,strong)
    if f is None:return frame
    return f,{0:0,b:0,v:int(not neg)},sum((x,y)!=(u,v) for x,y,u,v in zip(tags,roles,t,r))
