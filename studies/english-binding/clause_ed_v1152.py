"""English readout: typed numeric arrays only. Empty positions abstain."""
from read_ed_v1147 import express
from packet_ed_v1150 import layout
import numpy as np
def render(pack,backup,kind,offset,above,spec):
    assert pack.shape==(len(kind),337) and backup.shape==(len(kind),192)
    assert offset[0]==0 and offset[-1]==len(kind)
    _,good,w=express(pack[:,None,:],backup[:,None,:],*spec)
    values=[a if b else None for a,b in zip(w[:,0].tolist(),good[:,0].tolist(),strict=True)]
    order=[];out=[]
    for i,j in zip(offset,offset[1:]):
        assert kind[i:i+3].tolist()==[0,1,2] and np.all(kind[i+3:j]>=3)
        ids=layout(kind[i:j],above)
        z=[values[i+k] for k in ids]
        order.append(ids.tolist())
        out.append(' '.join(z)if all(z)else None)
    return dict(values=values,order=order,out=out)
