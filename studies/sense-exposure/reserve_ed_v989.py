"""Conserve the previous score mass of meanings with no new evidence."""
import numpy as np

def redistribute(ptr,key,old,new,count):
    n=len(ptr)-1
    owner=np.repeat(np.arange(n),np.diff(ptr))
    supported=count[key]>0
    def total(p):return np.bincount(owner,weights=p*supported,minlength=n)
    before=total(old)
    after=total(new)
    scale=np.divide(before,after,out=np.ones_like(before),where=after>0)
    hard=np.where(supported,new*scale[owner],old).astype('f')
    assert np.array_equal(old[~supported],hard[~supported])
    assert np.allclose(total(hard),before,atol=2e-7)
    assert np.isfinite(hard).all()
    return dict(reserve=hard,blend=.5*(hard+new))
