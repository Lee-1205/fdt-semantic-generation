"""Factor spatial windows into fixed addresses and scalars without a dense stream."""
import numpy as np
from context_verb_ed_v1752 import addresses
def window(z,o,p,bank,tick):
    q=addresses(z,bank,tick)
    # Unrecognized priors must be silent, not alternative words.
    assert not np.any(z['pw'][q<0])
    document=np.searchsorted(o,p,side='right')-1
    offset=np.array([-1,-2,-3,-4,-5,-6,1,2,3,4,5,6])
    t=p[:,None]+offset
    inside=(t>=o[document,None])&(t<o[document+1,None])
    rows=np.where(inside,t,p[:,None])
    idx=q[rows];g=z['mark'][rows]
    allowed=inside&(idx!=q[p,None])&(idx>=0)
    gain=np.where((g==7)|(g==8),1.,np.where(g>0,.38,.55))
    return np.where(allowed,idx,-1).astype('i2'),(allowed*gain/(np.abs(offset)**.65)).astype('f')
