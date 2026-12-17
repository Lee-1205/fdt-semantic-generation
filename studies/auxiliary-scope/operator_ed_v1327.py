"""Render a negation bound to a specific auxiliary from typed numeric state."""
from lexeme_ed_v1224 import realize
import numpy as np
def attach(z,y,level,invert=False):
    order=[]
    for i,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
        ids=y['order'][i].copy()
        aux=[k for k in ids if z['kind'][l+k]==13]
        for j in np.flatnonzero(level[l:r]):
            j=int(j);q=int(level[l+j]-1)
            assert z['neg'][l+j] and z['kind'][l+j]==15 and 0<=q<=len(aux)
            if invert:q=(q+1)%(len(aux)+1)
            ids.remove(j)
            ids.insert(ids.index(aux[q-1])+1 if q else ids.index(aux[0]),j)
        order.append(ids)
    return realize(z,dict(y,order=order),[None]*len(y['values']))
