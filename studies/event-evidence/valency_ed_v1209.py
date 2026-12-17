"""V1209. Post-binding valency check on numeric packet alone.
Withhold a proposed transitive reading only when two independent training cues match."""
import numpy as np
def check(z,table,guard):
    i=z['offset'][:-1];P=z['P'][:,:192]
    obj=(P[i+2]@table['ad'].T).max(axis=1)>.99
    verbs=np.zeros_like(obj)
    for l in range(0,len(i),256):
        guard()
        sel=slice(l,l+256)
        verbs[sel]=(P[i[sel]+1]@table['weak'].T).max(axis=1)>.99
    return obj,verbs,obj&verbs
def subset(z,drop):
    n=np.diff(z['offset']);sel=np.repeat(~drop,n)
    q={k:v[sel]for k,v in z.items()if k not in ('modes','offset')}
    q['offset']=np.r_[0,np.cumsum(n[~drop])].astype('i')
    q['modes']=z['modes'][~drop]
    return q
