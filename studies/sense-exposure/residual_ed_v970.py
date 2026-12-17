"""Context likelihood contrast within each part of speech."""
import numpy as np
def posterior(own,logits,n):
    maximum=np.full(n,-np.inf)
    np.maximum.at(maximum,own,logits)
    a=np.exp(logits-maximum[own])
    return (a/np.bincount(own,weights=a,minlength=n)[own]).astype('f')


def split(x,ptr,h,local,kc,prior,z):
    # Divide the coarse posterior by the persistent marginal. Conditional centering
    # is candidate-specific, never contrasts two occurrences of the same word.
    own=np.repeat(np.arange(len(x)),np.diff(ptr))
    tag=z['label'][h].astype(int)
    pos=(tag>=26).astype(int);c=np.minimum(tag,39)
    def ratio(a):
        a=a.astype('f')
        mass=np.stack([a[:,:26].sum(1),a[:,26:].sum(1)],1)
        return np.log(np.maximum(1.e-15,a[own,c])/np.maximum(1.e-15,mass[own,pos]))
    evidence=ratio(kc)-ratio(prior)
    stay=ratio(prior)-ratio(np.broadcast_to(z['prior'],kc.shape))
    evidence=np.where(tag<40,np.clip(evidence,-4.,4.),0.)
    stay=np.where(tag<40,np.clip(stay,-4.,4.),0.)
    logits=np.log(np.maximum(1.e-27,local))
    def vote(extra):return posterior(own,logits+.7*extra,len(x))
    return dict(local=local,prior_only=vote(stay),delta=vote(evidence),
        partial=vote(evidence+.25*stay),both=vote(evidence+stay))
