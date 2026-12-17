"""Fuzzy subgroups within a word. Serializable without training examples.
Split parameters and acceptance from unlabelled neural/topical features.
"""
import numpy as np

def unit(x):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))

def fuse(k,t):
    return np.concatenate((unit(k)*.8,unit(t)*.6),axis=-1)

def learn(x,fold,seed,guard):
    rng=np.random.default_rng(seed)
    center=[];scale=[];branches=[];count=[];testgain=[]
    def step(ix):
        k=len(branches)
        if k%64==0:guard()
        v=x[ix]
        branches.append([-1,-1]);count.append(len(v))
        center.append(v.mean(0));scale.append(1.);testgain.append(0.)
        if len(ix)<16:return k
        t=fold[ix]
        if t.sum()<9 or (~t).sum()<4:return k
        a=v[t];test=v[~t]
        va=a[rng.integers(len(a))];vb=a[np.argmin(a@va)]
        def split(m,u,w):return m@(u-w)>.5*(u@u-w@w)
        for _ in range(6):
            c=split(a,va,vb)
            if min(c.sum(),(~c).sum())<3:return k
            va=a[c].mean(0);vb=a[~c].mean(0)
        j=split(test,va,vb)
        if j.all()or not j.any():return k
        gain=((test-a.mean(0))**2).sum(-1)-((test-np.where(j[:,None],va,vb))**2).sum(-1)
        testgain[k]=float(gain.mean())
        if gain.mean()<.008 or sum(gain>0)<.5*len(gain):return k
        which=split(v,va,vb)
        n=int(which.sum());m=len(ix)-n
        if min(n,m)<5:return k
        diff=v[which].mean(0)-v[~which].mean(0)
        if n*m/(n+m)*(diff@diff)<.6:return k
        scale[k]=float(7/max(diff@diff,1.e-6))
        branches[k]=[step(ix[which]),step(ix[~which])]
        return k
    step(np.arange(len(x)))
    return dict(child=np.array(branches),mean=np.array(center),count=np.array(count),gain=np.array(testgain),scale=np.array(scale,'f'))

def predict(x,g):
    mass={0:np.ones(len(x),'f')};leaf=[]
    for i,(a,b)in enumerate(g['child']):
        if a<0:leaf.append(i);continue
        u,v=g['mean'][a],g['mean'][b]
        z=(x@(u-v)-.5*(u@u-v@v))*g['scale'][i]
        p=1/(1+np.exp(-z.clip(-35,35)))
        mass[a]=mass[i]*p;mass[b]=mass[i]*(1-p)
    p=np.stack([mass[k] for k in leaf],axis=-1)
    assert np.allclose(p.sum(-1),1.,atol=1.e-5)
    return p
