"""V927. Hierarchical two-view induction from sentences, no label access.
The number of leaves is inferred separately per spelling. Disagreement
between views is retained as uncertainty. Deploy only learned parameters."""
import numpy as np
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-7)
def layout(o):
    return np.repeat(np.arange(len(o)-1,dtype='i'),np.diff(o))
def adjacent(x,s,j,d):
    u=j+d;h=u.clip(0,len(x)-1)
    return np.where((u==h)&(s[h]==s[j]),x[h],0)
def fit_prior(x,s,V,guard):
    # Hellinger features of the conditional left and right distributions.
    # The alphabet of descriptors is a compression parameter, not a class count.
    freq=np.bincount(x,minlength=V)
    keys=np.argsort(-freq,kind='stable')[:512]
    loc=np.full(V,-1,'i');loc[keys]=np.arange(len(keys))
    prior=np.zeros((V,128),'f')
    ok=np.flatnonzero(freq>=2)
    rg=np.random.default_rng(927)
    for l,d in enumerate((-1,1)):
        guard()
        j=np.arange(len(x))
        k=loc[adjacent(x,s,j,d)]
        cnt=np.zeros((len(ok),512),'f')
        ii=np.full(V,-1,'i');ii[ok]=np.arange(len(ok))
        mask=(k>=0)&(ii[x]>=0)
        np.add.at(cnt,(ii[x[mask]],k[mask]),1.)
        base=cnt.sum(0);base/=base.sum()
        cnt+=5*base
        cnt/=cnt.sum(1,keepdims=True)
        # Stable projection shared across all anchors.
        proj=rg.choice([-1.,1.],(512,64)).astype('f')/8
        prior[ok,64*l:64*l+64]=(np.sqrt(cnt)-np.sqrt(base))@proj
    prior=unit(prior)
    return dict(frequency=freq,prior=prior)
def view(x,s,j,side,bank):
    # Left and right see disjoint sites. Remove recurrences of the center.
    vec=bank['prior']
    def read(d):
        v=adjacent(x,s,j,side*d)
        return vec[np.where(v==x[j],0,v)]
    a=read(1);b=read(2)
    return unit(np.concatenate([a,.6*b,.6*unit(read(3)+read(4)+read(5)+read(6))],1))
def cut(a,u,v):return (a@(u-v))-.5*(u@u-v@v)
def sigmoid(x):return 1/(1+np.exp(-x.clip(-30,30)))
def grow(L,R,fold,guard):
    centers=[];kids=[];support=[];evidence=[];scale=[]
    def node(ix):
        k=len(kids)
        if k%64==0:guard()
        l,r=L[ix],R[ix]
        centers.append(np.stack([l.mean(0),r.mean(0)]))
        kids.append([-1,-1]);support.append(len(ix));evidence.append([0.,0.,0.,0.]);scale.append([1.,1.])
        if len(ix)<24:return k
        sel=fold[ix]
        if sel.sum()<15 or (~sel).sum()<6:return k
        u,v=l[sel],r[sel];a,b=l[~sel],r[~sel]
        # Find directions of maximal cross-view covariance without materialising a square kernel.
        A=u-u.mean(0);B=v-v.mean(0)
        w=A[:,np.argmax(np.sum(A*A,axis=0))]
        for turn in range(6):
            d=unit(w@B);w=B@d
            c=unit(w@A);w=A@c
        if np.linalg.norm(w)<1.e-5:return k
        # Proposals only see training fold values.
        vote=(A@c+B@d)>0
        if min(vote.sum(),(~vote).sum())<5:return k
        def pair(x):return x[vote].mean(0),x[~vote].mean(0)
        lu,lv=pair(u);ru,rv=pair(v)
        def gain(x,y,aa,bb,ref):
            j=cut(x,*aa)>0
            loss=np.sum((y-np.where(j[:,None],*bb))**2,axis=1)
            base=np.sum((y-ref)**2,axis=1)
            return base-loss
        gl=gain(a,b,(lu,lv),(ru,rv),v.mean(0))
        gr=gain(b,a,(ru,rv),(lu,lv),u.mean(0))
        z=(gl+gr)*.5
        evidence[k]=[gl.mean(),gr.mean(),z.mean(),z.std()/np.sqrt(len(z))]
        if min(gl.mean(),gr.mean())<=0 or z.mean()<=max(.001,evidence[k][3]):return k
        split=(cut(l,lu,lv)+cut(r,ru,rv))>0
        if min(split.sum(),(~split).sum())<6:return k
        kids[k]=[node(ix[split]),node(ix[~split])]
        p,q=kids[k]
        scale[k]=5/np.maximum(np.sum((centers[p]-centers[q])**2,axis=1),.05)
        return k
    node(np.arange(len(L)))
    return dict(centers=np.array(centers,'f'),kids=np.array(kids,'i'),support=np.array(support,'i'),
                evidence=np.array(evidence,'f'),scale=np.array(scale,'f'))
def predict(l,r,tree,mode='both'):
    p=[None]*len(tree['kids']);p[0]=np.ones(len(l),'f');leaves=[]
    for i,(a,b)in enumerate(tree['kids']):
        if a<0:leaves.append(i);continue
        u,v=tree['centers'][a],tree['centers'][b]
        sl,sr=tree['scale'][i]
        left=cut(l,u[0],v[0])*sl
        right=cut(r,u[1],v[1])*sr
        score=left if mode=='left' else right if mode=='right' else left+right
        t=sigmoid(score)
        p[a]=p[i]*t;p[b]=p[i]*(1-t)
    w=np.stack([p[k]for k in leaves],axis=-1)
    assert np.isfinite(w).all()and np.allclose(w.sum(-1),1.,atol=1e-5)
    return w
def unpack(model):
    return {int(k):{n:t[j:j+m]for n,t in model.items()if n not in ('order','prior','frequency')}
            for k,j,m in model['order']}
