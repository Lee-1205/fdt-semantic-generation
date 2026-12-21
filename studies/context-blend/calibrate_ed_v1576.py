"""Disentangle noun sense frequency by training source. Calibrate context on
training documents outside each prototype estimate. No tuning on held outputs.
"""
import numpy as np
from read_ed_v1102 import unit

METHODS=['mixed_counts','natural_counts','gloss_counts','trained_prior','calibrated','rotated','context_only','balanced']

def memory(x,y,h,gloss,tick):
    tick()
    cnt=np.bincount(y,minlength=len(h))
    model=dict(cnt=cnt,gloss=gloss)
    for k,(a,b) in enumerate([(201,297),(393,489)]):
        values=x[:,a:b].copy()
        mu=values.mean(0)
        S=np.zeros((len(h),96),'f')
        np.add.at(S,y,unit(values-mu))
        _,ind=np.unique(h,return_inverse=True);ind=ind.ravel()
        T=np.zeros_like(S);np.add.at(T,ind,S)
        model['mu'+str(k)]=mu
        model['one'+str(k)]=unit(S)
        model['other'+str(k)]=unit(T[ind]-S)
    return model

def design(model,x,j):
    c=model['cnt'][j];g=model['gloss'][j];prior=np.column_stack([
        np.log1p(c),np.log1p(g),np.log1p(c+g),c>0,g>0,c>1,c>4])
    vec=[]
    for k,(a,b) in enumerate([(201,297),(393,489)]):
        z=unit(x[:,a:b]-model['mu'+str(k)])
        sim=np.einsum('ij,ij->i',z,model['one'+str(k)][j])
        cross=np.einsum('ij,ij->i',z,model['other'+str(k)][j])
        vec.extend([sim,sim*(c>1),sim*(c>4),sim*np.log1p(c),cross])
    return np.column_stack([prior,*vec])
def candidates(g,o):
    cnt=np.where(g>=0,o[g+1]-o[g],0)
    return np.repeat(np.arange(len(g)),cnt),np.repeat(o[g]-cnt.cumsum()+cnt,cnt)+np.arange(cnt.sum())

def predict(X,groups,o,donor,model,coef,valid,tick):
    # donor permutes the context inside a predicted family/mark group.
    ix,j=candidates(groups,o)
    scores=np.empty((len(j),len(METHODS)),'f')
    for a in range(0,len(j),4096):
        tick()
        t=slice(a,a+4096);l=ix[t];k=j[t]
        d=design(model,X[l],k)
        e=design(model,X[donor[l]],k)
        scores[t]=np.column_stack([model['cnt'][k]+model['gloss'][k],
            model['cnt'][k],model['gloss'][k],d[:,:7]@coef[0,:7],
            d@coef[1],e@coef[1],d[:,7:]@coef[1,7:],d@coef[2]])
    assert np.isfinite(scores).all()
    def pick(sel):
        z=np.full((len(groups),len(METHODS)),-1,'i')
        for col,v in enumerate(scores.T):
            tick();mx=np.full(len(groups),-np.inf,'f')
            np.maximum.at(mx,ix[sel],v[sel])
            k=np.flatnonzero(sel&(v==mx[ix]))
            if len(k):
                at=k[np.r_[True,np.diff(ix[k])!=0]];z[ix[at],col]=j[at]
        return z
    return dict(full=pick(np.ones(len(j),bool)),alternative=pick(valid[j]))
