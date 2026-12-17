"""Discrete event attributes inferred upstream. Decoder sees typed channels only."""
import numpy as np
from packet_ed_v1150 import layout
def encode_modes(off,kind,site,neg):
    # Finite auxiliary construal, object topicalization, framing adverb.
    # No absolute distance, original permutation or input length leaves E.
    flags=np.zeros((len(off)-1,3),bool)
    for j,(l,r)in enumerate(zip(off,off[1:])):
        K=kind[l:r];u=site[l:r];s,v,o=u[:3]
        flags[j]=[np.any((K==13)&(u<s)),o<v,np.any((K==15)&(u<s)&~neg[l:r])]
    return flags
def symbols(k,neg):
    # Keep type, split out negation on the governed verb or noun.
    return k+31*neg.astype('i')
def fit(off,kind,site,flags,neg):
    stats=np.zeros((9,62,62),'i')
    for j,(l,r)in enumerate(zip(off,off[1:])):
        z=symbols(kind[l:r],neg[l:r])
        m=flags[j]@[1,2,4]
        a,b=np.where(site[l:r,None]<site[None,l:r])
        for t in (8,m):np.add.at(stats[t],(z[a],z[b]),1)
    return stats
def arrange(kind,neg,flags,stats,old):
    # Back off to pooled training counts for sparse cells.
    m=flags@[1,2,4];z=symbols(kind,neg)
    sub=np.ix_(z,z)
    all_=stats[8][sub].astype(float)
    prev=old[np.ix_(kind,kind)]
    prior=(all_+prev/(prev+prev.T)*2)/(all_+all_.T+2)
    a=stats[m][sub].astype(float)
    score=(a+prior*2)/(a+a.T+2)
    # Preserve reference order within ties of one repeated type.
    return np.argsort(-score.sum(1),kind='stable')
def render(z,words,stats,old,route):
    off=z['offset'];modes=z['modes'].copy();neg=z['neg'].copy()
    assert set(z)=={'offset','modes','neg','kind'}
    if route=='flat':modes[:]=False
    if route=='remove_polarity':neg[:]=False
    if route=='toggle_inversion':modes[:,0]^=True
    if route=='normal' or route.startswith('remove_'):
        if route=='remove_inversion':modes[:,0]=False
        if route=='remove_object':modes[:,1]=False
        if route=='remove_frame':modes[:,2]=False
    order=[];out=[]
    for j,(l,r)in enumerate(zip(off,off[1:])):
        k=z['kind'][l:r]
        ids=layout(k,old) if route=='old'else arrange(k,neg[l:r],modes[j],stats,old)
        y=[words[l+i]for i in ids]
        order.append(ids.tolist())
        out.append(' '.join(y)if all(y)else None)
    return dict(order=order,out=out)
def polarity(pack,head):
    # Mark only attributes supported in training, without any orthographic lookup at inference.
    s=pack[:,:192]@head['axis'].T
    return ((s>.97)&(pack[:,192:241].argmax(1)[:,None]==head['gram'])).any(1)
