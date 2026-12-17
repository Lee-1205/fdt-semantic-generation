"""Select a complete post-object noun group from fuzzy grammar, prior and context."""
import numpy as np
from components_ed_v1096 import unit

def geometry(tags,o,g,vs,objs,sids):
    # No annotations in the proposal. Exactly one head, optional determiner.
    tag=np.array(g['tags'])[tags];end=o[sids+1]
    prep=objs+1
    good=(vs<objs)&(prep+1<end)
    cap=lambda a:np.minimum(a,end-1)
    good&=np.isin(tag[cap(prep)],['IN','TO'])
    head=prep+1+(tag[cap(prep+1)]=='DT')
    good&=(head<end)&np.isin(tag[cap(head)],['NN','NNP','NNPS','NNS','PRP'])
    return good,np.column_stack((vs,objs,prep,head))

def pack(X,o,idx,sids):
    assert X.shape[1]==337 and (o[sids,None]<=idx).all() and (idx<o[sids+1,None]).all()
    right=idx[:,3]+1
    shape=(right<o[sids+1])[:,None]
    nx=X[np.minimum(right,o[sids+1]-1)]*shape
    return dict(heads=X[idx],next=nx,dt=(idx[:,3]==idx[:,2]+2),end=~shape[:,0])
def design(z):
    V=z['heads'].astype('d')
    v,n,p,h=[V[:,i,:192]for i in range(4)]
    C=V[:,:,241:]
    G=V[:,:,192:241]
    nxt=z['next']
    syntax=np.column_stack([np.ones(len(n)),z['dt'],z['end'],G.reshape(len(n),-1),nxt[:,192:241]])
    local=np.column_stack([syntax,p,h,nxt[:,:192],unit(p*h),unit(nxt[:,:192]*h)])
    context=np.column_stack([local,C.reshape(len(n),-1),nxt[:,241:],unit(C[:,3]*C[:,2])])
    orient=np.column_stack([np.ones(len(n)),2*p,v,n,h,unit((v-n)*p),unit(p*h),unit((v-n)*h)])
    rich=np.column_stack([orient,G.reshape(len(n),-1)*.3,C.reshape(len(n),-1)*.5,
          .5*unit((C[:,0]-C[:,1])*C[:,3]),.5*unit((C[:,0]-C[:,1])*C[:,2])])
    return dict(syntax=syntax,local=local,context=context,orient=orient,rich=rich)
