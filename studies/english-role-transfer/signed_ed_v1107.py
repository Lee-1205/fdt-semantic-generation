"""Signed context. Use only the two fuzzy channels and the morphological mark.
The same coordinates are used on both sides. Reversal negates the new features.
"""
import numpy as np
from read_ed_v1102 import embed,inputs,unit

def neighbours(mark,o):
    assert o[0]==0 and o[-1]==len(mark) and (np.diff(o)>0).all()
    return np.repeat(np.arange(len(o)-1),np.diff(o))

def signed(z,o,s,u,B):
    # Skip an identical nonempty Kp pattern. Unknown neighbors carry no Kp mass.
    w=np.zeros((len(u),96),'f');f=np.zeros((len(u),9),'f')
    p=z['p'];pw=z['pw'];t=z['mark']
    M=unit(B[:,96:]);G=np.eye(9,dtype='f')
    for k in range(1,6):
        for side in [-1,1]:
            q=u+side*k
            i=np.where((o[s[u]]<=q)&(q<o[s[u]+1]))[0]
            j=q[i]
            keep=np.any(p[u[i]]!=p[j],1)|np.any(pw[u[i]]!=pw[j],1)
            # Keep syntactic cues even for function words with empty semantic priors.
            f[i]+=G[t[j]]*(side/k)
            i=i[keep];j=j[keep]
            v=unit(np.einsum('ni,nid->nd',pw[j].astype('f'),M[p[j]],optimize=False))
            w[i]+=v*(side/k**.65)
    return unit(w),unit(f)

def features(z,o,s,u,B):
    g,p,c=embed(z,u,u,B)
    w,f=signed(z,o,s,u,B)
    return np.column_stack([inputs(g,p,c),w,unit(p[:,96:]*w),f])
