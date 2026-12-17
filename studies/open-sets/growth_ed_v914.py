"""Adaptive, overlapping occurrence sets. No requested cluster count or target labels.
Fit on ordered neural responses to TRAIN. Deploy by replaying the saved splits.
"""
import numpy as np
def unit(x):
    return x/np.maximum(1.e-6,np.linalg.norm(x,axis=-1,keepdims=True))
def space(f,avg=None):
    f=np.array(f,np.float32)
    avg=f.mean(0,dtype=np.float64).astype('f') if avg is None else avg
    f-=avg
    for l,h,alpha in ((0,64,.55),(64,224,.68),(224,264,.50)):
        f[:,l:h]=unit(f[:,l:h])*alpha
    return unit(f),avg

def induce(x,words,partition,guard):
    # Two-means splits on one fold, then test gain on separate sentences.
    # Accepted children refit on all TRAIN examples. Leaf IDs are local to a snapshot.
    rng=np.random.default_rng(914)
    centers=[];counts=[];child=[];score=[];entropy=[];hard=np.empty(len(x),'i')
    stop={}
    def assign(m,a,b):
        d=a-b
        return (m@d)>.5*(d@a+d@b)
    def visit(indices,depth=0):
        i=len(child);n=len(indices)
        if i%100==0:guard()
        child.append([-1,-1]);counts.append(n);score.append([0.,0.])
        v=x[indices]
        mu=v.mean(0)
        centers.append(mu)
        def end(reason):
            stop[reason]=stop.get(reason,0)+1
            hard[indices]=i
            return i
        if n<20:return end('support')
        train=partition[indices]
        if train.sum()<12 or (~train).sum()<4:return end('fold')
        m=v[train];p=m.mean(0)
        a=m[rng.integers(len(m))]
        b=m[np.argmin(m@a)]
        for j in range(6):
            u=assign(m,a,b)
            if min(u.sum(),len(u)-u.sum())<3:return end('rare')
            a,b=m[u].mean(0),m[~u].mean(0)
        q=v[~train]
        pick=assign(q,a,b)
        if not pick.any()or pick.all():return end('validation_zero')
        gain=((q-p)**2).sum(-1)-((q-np.where(pick[:,None],a,b))**2).sum(-1)
        score[i][0]=float(gain.mean())
        if gain.mean()<.012:return end('validation_gain')
        side=assign(v,a,b)
        l=indices[side];r=indices[~side]
        if min(len(l),len(r))<8:return end('support')
        if min(len(np.unique(words[l])),len(np.unique(words[r])))<2:return end('single_form')
        diff=v[side].mean(0)-v[~side].mean(0)
        saved=len(l)*len(r)/n*(diff@diff)
        score[i][1]=float(saved)
        if saved<1.25:return end('penalty')
        if depth>80:raise RuntimeError('degenerate tree')
        del v,m,q,indices
        child[i]=[visit(l,depth+1),visit(r,depth+1)]
        return i
    visit(np.arange(len(x)))
    return dict(mu=np.array(centers),count=np.array(counts),child=np.array(child),gain=np.array(score),terminal=hard),stop

def read(x,tree,guard,threshold=.02):
    # Soft mass on both branches. Compress only tiny paths, renormalize at the end.
    child=tree['child'];mu=tree['mu']
    rows=[];cols=[];data=[]
    stack=[(0,np.arange(len(x)),np.ones(len(x),np.float32))]
    steps=0
    while stack:
        i,k,p=stack.pop()
        steps+=1
        if steps%128==0:guard()
        l,r=child[i]
        if l<0:
            rows.append(k);cols.append(np.full(len(k),i,'i'));data.append(p)
            continue
        a,b=mu[l],mu[r]
        d=a-b
        # Log-odds per sibling pair. Keep relative mass based on distance to the bisector.
        z=(x[k]@d-.5*(d@a+d@b))/max(float(d@d),1.e-6)
        s=1/(1+np.exp(-np.clip(10*z,-25,25)))
        left=p*s;right=p-left
        for j,w,best in ((l,left,s>=.5),(r,right,s<.5)):
            keep=(w>=threshold)|best
            if keep.any():stack.append((j,k[keep],w[keep]))
    u=np.concatenate(rows);v=np.concatenate(cols);w=np.concatenate(data)
    order=u.argsort(kind='stable')
    cnt=np.bincount(u,minlength=len(x))
    assert cnt.min()>0
    scale=np.bincount(u,weights=w)
    assert np.all(scale>0)
    val=(w/scale[u]).astype('f')
    return dict(offset=np.cumsum(np.r_[0,cnt]),leaf=v[order],wt=val[order],retained=scale.astype('f'))
