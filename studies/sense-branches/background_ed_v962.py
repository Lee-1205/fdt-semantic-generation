"""Context normalization. No comparisons against other uses at inference."""
import numpy as np
from evidence_ed_v943 import posterior
def score(ptr,h,prob,o,base):
    N=len(ptr)-1
    owner=np.repeat(np.arange(N),np.diff(ptr))
    span=np.repeat(np.arange(len(o)-1),np.diff(o))
    length=np.diff(o)[span]
    bound=np.stack([np.arange(N)-o[span],o[span+1]-1-np.arange(N)])
    expected=base['kc'][h]+base['graph'][np.minimum(3,length[owner]//8),h]
    expected+=(length[owner]-1)*base['gloss'][h]
    for r in range(1,11):
        for side in (0,1):
            expected+=.7*(bound[side,owner]>=r)*base['local'][h,2*min(r-1,2)+side]/(r**.57)
    return posterior(owner,np.log(prob.clip(1.e-20))-expected,N)
