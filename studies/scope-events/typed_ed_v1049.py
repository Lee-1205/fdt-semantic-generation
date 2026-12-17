"""Predeclared typed binding variant for the two-actor, one-transfer frame only."""
import torch,numpy as np
from torch.nn import functional as F
def partition(sc):
    # Dynamic programming for complete transfer frames. Search all spans <=32 units.
    # No input length-to-event-count conversion. Null roles cost a penalty.
    tags=sc.numpy()
    n=len(tags)
    primary=tags.argmax(1)
    strength=tags[:,1:7]-np.max(tags,axis=1,keepdims=True)
    # Count support for a weak actor alongside confident agents and recipients.
    hard=np.eye(8,dtype=np.float32)[primary,1:7]
    actor=strength[:,1:3].max(1)
    support=np.where(hard[:,1:3].sum(1)>0,1.,np.clip((actor+6.)/2.,0.,1.))
    hard[:,1]=support;hard[:,2]=0.
    targets=np.array([1.,2.,0.,1.,1.,1.])
    c=np.vstack([np.zeros(6),np.cumsum(hard,axis=0)])
    score=tags[:,7]-tags[:,:7].max(1)
    score=np.clip(score,-12.,5.)
    score[-1]=0.
    dist=np.full(n+1,-np.inf);dist[0]=0.
    parent=np.zeros(n+1,dtype=int)
    for j in range(1,n+1):
        a=max(0,j-32)
        mismatch=np.abs((c[j]-c[a:j])-targets)
        # Verb count is fallible. Other slots must corroborate an additional event.
        penalty=6*mismatch[:,:5].sum(1)+4*mismatch[:,5]
        s=dist[a:j]+score[j-1]-penalty
        best=s.argmax();dist[j]=s[best];parent[j]=a+best
    cuts=[];j=n
    while parent[j]:
        j=parent[j];cuts.append(int(j-1))
    return cuts[::-1]
def bindtyped(net,records,bank,charge,guard):
    a={k:torch.from_numpy(x)for k,x in bank.items()}
    # Linear projection learned from train input typography. No decoded words, role offsets or answer indices.
    projection=torch.linalg.pinv(a['quantity'])@a['lower']
    cuts=[];groups=[];doc=[0]
    for rec in records:
        sc=rec[-1].clone()
        typ=rec[0][:,:96]
        # Exclude strong non-actors from both actor slots. Soft prior from distributional similarity.
        delta=(typ@a['other'].T).amax(1)-(typ@a['actors'].T).amax(1)
        sc[:,2:4]-=32.*(delta-.12).clamp_min(0)[:,None]
        # A plausible actor should not be consumed as a separator.
        # Suppress a cut only when type evidence and a competitive role log-score coexist.
        plaus=(.12-delta).mul(50.).sigmoid()
        role=(sc[:,2:4].amax(1)+6.).sigmoid()
        sc[:,7]-=24.*plaus*role
        # Consistent slot interpretation also when a neighboring adverb competes with a verb.
        sc[:,6]=sc[:,6]*2.
        ix=partition(sc)
        cuts.append(ix)
        last=0
        for stop in ix+[len(sc)-1]:
            groups.append([t[last:stop+1]for t in rec[:3]+[sc]])
            last=stop+1
        doc.append(len(groups))
    assert len(groups)<=5500
    z=[];marks=[]
    for i in range(0,len(groups),96):
        guard();batch=groups[i:i+96]
        assert max(len(f[0])for f in batch)<=256
        x,u,lg,sc=[torch.nn.utils.rnn.pad_sequence(t,batch_first=True,padding_value=(-1.e4 if j==3 else 0.))for j,t in enumerate(zip(*batch))]
        mask=(x[:,:,-128:].abs().sum(-1)>0).float()
        charge('bind')
        (slots,act,_),diag=net.bind(x,u,lg,sc,mask[:,None,:],None)
        loc=diag[0].squeeze(1)
        # Exact marginal for two different positions, not two different identities.
        # Lower temperature to avoid blended actor vectors.
        pair=loc[:,1,:,None]+loc[:,2,None,:]
        pair=pair.masked_fill(torch.eye(pair.size(1),dtype=torch.bool),-1.e6)
        w=(3.*pair.flatten(1)).softmax(1).reshape_as(pair)
        att=torch.stack([w.sum(2),w.sum(1)],1)
        slots[:,0,1:3]=F.normalize(att@x[:,:,-128:],dim=-1)
        pos=loc.argmax(-1)
        pos[:,1:3]=att.argmax(-1)
        # Retain case scores independently to separate style from content.
        q=loc[:,3].softmax(1)[:,None,:]@x[:,:,:96]
        strength=((q@a['quantity'].T).amax(-1,keepdim=True)-.90).mul(120.).sigmoid()
        slots[:,:,3]=F.normalize((1.-strength)*slots[:,:,3]+strength*(q@projection),dim=2)
        sim=(x[:,:,:96]@net.value.T).amax(2)
        flip=((sim-a['threshold'])*a['scale']).sigmoid()
        p=.5-.5*torch.prod(1.-2.*flip*mask,dim=1)
        pol=torch.stack([1.-p,p],1)
        marks.append(pos)
        z.append(torch.cat([q.reshape(len(x),-1)for q in (slots,act,pol)],1))
    vec=torch.cat(z)
    assert vec.shape==(len(groups),648)and vec.isfinite().all()
    return vec,torch.cat(marks),np.array(doc),cuts
