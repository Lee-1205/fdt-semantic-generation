"""Grouped log-likelihood over a frozen training inventory. No token identities."""
import numpy as np
from components_ed_v1096 import unit
from usage_ed_v1754 import parts
def expand(g,o):
    n=np.diff(o)[g]
    first=n.cumsum()-n
    row=np.repeat(np.arange(len(g)),n)
    target=np.repeat(o[g]-first,n)+np.arange(len(row))
    return row,target,first

def bank(A,B,y,t,n):
    model={}
    for name,X,j in [('natural',A,y),('gloss',B,t)]:
        count=np.bincount(j,minlength=n)
        model[name+'_count']=count
        mu=X.mean(0)
        model[name+'_mu']=mu
        buf=np.zeros((n,X.shape[1]),'f')
        np.add.at(buf,j,np.hstack([unit(z)for z in parts(X-mu)]))
        model[name]=np.hstack([unit(z)for z in parts(buf)])
    return model
def columns(H,X,G,O,tick):
    row,t,first=expand(G,O)
    n=H['natural_count'][t];h=H['gloss_count'][t]
    data=[np.log1p(n),np.log1p(h),np.log1p(n+h),n>0,h>0,n>1,n>4,h>1,h>4]
    tags=['count']*len(data)
    Z=parts(X-H['natural_mu'])
    for k,tag in enumerate(['cue','left','right','grammar']):
        for name,c in [('natural',n),('gloss',h)]:
            a=unit(Z[k]);b=parts(H[name])[k]
            value=np.zeros(len(row),'f')
            for j in range(0,len(row),4096):
                if j%65536==0:tick()
                r=slice(j,j+4096)
                value[r]=np.einsum('ij,ij->i',a[row[r]],b[t[r]])
            data.extend([value,value*(c>1),value*np.log1p(c)])
            tags.extend([tag]*3)
    X=np.column_stack(data).astype('f')
    assert np.isfinite(X).all()
    return X,first,t,row,tags

def optimize(U,first,row,gold,tick,steps=9):
    U=U.astype('d');w=np.zeros(U.shape[1])
    assert len(first)==len(gold)
    lam=10.;history=[]
    for j in range(steps):
        tick(1,1)
        val=U@w
        exp=np.exp(val-np.maximum.reduceat(val,first)[row])
        prob=exp/np.add.reduceat(exp,first)[row]
        loss=-np.log(prob[gold]).sum()+.5*lam*w@w
        means=np.add.reduceat(U*prob[:,None],first,axis=0)
        H=(U.T*prob)@U-means.T@means+lam*np.eye(len(w))
        grad=(means-U[gold]).sum(0)+lam*w
        w-=np.linalg.solve(H,grad)
        history.append(float(loss))
        assert np.isfinite(w).all()and np.max(np.abs(w))<100.
    assert np.max(np.diff(history))<.0001
    return w,history

def predict(X,first,targets,weight):
    score=X@weight
    return targets[np.minimum.reduceat(np.where(score==np.repeat(np.maximum.reduceat(score,first),
        np.diff(np.r_[first,len(score)])),np.arange(len(score)),len(score)),first)]
