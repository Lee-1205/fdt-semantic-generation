"""Raw contextual evidence and soft reallocation within each center's induced sets.
Input: vocabulary addresses in one sentence, independent frozen graph arrays.
Output: variable-length numeric group distributions and contextual signal only."""
import numpy as np
def describe(x,z):
    # No truncation of active groups. A center never votes for itself.
    s=z['offset'][x];count=z['offset'][x+1]-s
    total=int(count.sum())
    if not total:
        return [np.empty(0,'i')]*len(x),[np.empty((0,3),'f')]*len(x),np.zeros((len(x),len(z['size'])),'f')
    ix=np.repeat(s-np.cumsum(count)+count,count)+np.arange(total)
    cols=z['id'][ix];w=z['mass'][ix]
    t=np.repeat(np.arange(len(x)),count)
    # Hellinger coordinates reduce concentration on a single definition.
    state=np.zeros((len(x),len(z['size'])),'f')
    state[t,cols]=np.sqrt(w)
    # One sentence, weighted by distance, with duplicate center spellings excluded.
    j=np.arange(len(x));dist=abs(j[:,None]-j)
    W=(x[:,None]!=x)*np.power(1+dist,-.5).astype('f')
    context=W@state
    evidence=context[t,cols]
    reweight=w*evidence
    strength=np.bincount(t,weights=reweight,minlength=len(x)).astype('f')
    # If completely uninformative, preserve the prior.
    post=np.where(strength[t]>0,reweight/np.maximum(1.e-16,strength[t]),w)
    diff=np.sqrt(post)-np.sqrt(w)
    pos=np.cumsum(count)[:-1]
    return np.split(cols,pos),np.split(np.stack([w,post,diff],1),pos),context
