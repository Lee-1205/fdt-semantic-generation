"""Conservative local consistency on numerical evidence. No source strings or reference sites."""
import numpy as np
from collections import Counter
from order_ed_v1155 import encode_modes,polarity

def adjust(H,off,kinds,site,new,old,bounds,cues,g,learn,guard):
    tags=new[:,192:241].argmax(1)
    nominal=np.isin(tags,[g['tags'].index(tag) for tag in ['NN','NNS','NNP','NNPS']])
    det=tags==g['tags'].index('DT')
    subj=nominal|(tags==g['tags'].index('PRP'))
    prob=(new[:,:192]@cues['ad'].T).max(1)
    marked=prob>.99
    owner=np.repeat(np.arange(len(bounds)-1),np.diff(bounds))
    other=Counter(H[:,2])
    h=H.copy();changes=Counter()
    out=[];o=[0]
    def inside(i,j):return 0<=i<len(new) and owner[j]==owner[i]
    for j,(s,a,v,b) in enumerate(H.tolist()):
        if j%128==0:guard()
        l,r=off[j:j+2]
        event=dict(zip(site[l:r].tolist(),kinds[l:r].tolist()))
        assert len(event)==r-l and event[a]==0 and event[v]==1 and event[b]==2
        begin=bounds[owner[v]]
        # An argument selected at a high-confidence bare adjunct loses
        # to an independent determiner-headed NP ending immediately before it.
        if marked[b] and b-2>v and det[b-2] and inside(b-2,v) and not marked[b-1] and not other[b-1] and a not in (b-1,b-2):
            event[b]=18;event[b-1]=2;event[b-2]=21
            b-=1;h[j,3]=b;changes['move_object']+=1
        if a==begin and marked[a] and a+2==v and subj[a+1] and b>v:
            event[a]=17;event[a+1]=0
            a+=1;h[j,1]=a;changes['move_subject']+=1
        if a-1==begin and a<v<b and marked[begin] and not other[begin]:
            if event.get(begin)!=17:changes['front']+=1
            event[begin]=17
        if b-1>v and inside(b-1,v) and det[b-1] and a!=b-1 and not other[b-1] and b-1 not in event:
            event[b-1]=21;changes['determiner']+=1
        if v<b and inside(b+1,v) and marked[b+1] and b+1 not in event and not other[b+1]:
            event[b+1]=18;changes['tail']+=1
        out.extend(sorted((t,i)for i,t in event.items()));o.append(len(out))
    k,at=np.asarray(out,'i').T;o=np.asarray(o,'i')
    assert np.array_equal(at[o[:-1,None]+np.arange(3)],h[:,1:])
    assert (owner[at]==np.repeat(owner[h[:,2]],np.diff(o))).all()
    neg=polarity(old[at],learn)
    flags=encode_modes(o,k,at,neg)
    return h,at,dict(offset=o,kind=k,neg=neg,modes=flags),dict(changes)
