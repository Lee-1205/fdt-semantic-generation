"""Extract a two-slot amount only from the beginning of a unit.
The decoder gets two numeric slots and never gets the offsets.
Do not silently drop unmatched left context on an alleged initial phrase."""
import numpy as np
def measures(a,q,tag,bank,extra,labels):
    from support_ed_v1299 import select
    s,u,v,t=a['h'].T
    p,_,h=a['adj'].T
    test=select(a,q,labels)
    use=test['accept'].copy()
    slots=np.full((len(p),2),-1,'i')
    for i in np.flatnonzero(test['front']):
        k=p[i]
        l=a['o'][s[i]]
        if k<=l or tag[k-1]in (',',':','.'):continue
        use[i]=False
        if k<l+2 or tag[k-2] not in ('DT','CD') or tag[k-1] not in ('NN','NNS'):continue
        if k>l+2 and tag[k-3]not in (',',':','.'):continue
        if test['accept'][i]:
            slots[i]=[k-2,k-1];use[i]=True
    live=slots>=0
    values=np.zeros((len(s),2,241),'f')
    backup=np.zeros((len(s),2,192),'f')
    values[live]=bank[slots[live],:241];backup[live]=extra[slots[live]]
    return dict(P=values,backup=backup,keep=use,live=live[:,0],lead=test['front']),slots
