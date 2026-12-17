"""Explicit event scope with lexico-distributional evidence, followed by structured neural verbalization."""
import torch,numpy as np
from torch.nn import functional as F
from typed_ed_v1049 import partition
def qualify(x,bank):
    score=(x[:,:,:96]@bank['centers'].T-bank['limit'])*85.
    hit=score.sigmoid()
    c=bank['cls']
    sel,at=score[:,:,:-1].flatten(1).max(1)
    k=c[:-1][at%(len(c)-1)]
    op=torch.where(sel>0,k,0)
    where=at//(len(c)-1)
    cue=score[:,:,-1]
    negpos=cue.argmax(1)
    sign=torch.where(cue.amax(1)>0,1+(negpos>where).long(),0)
    return op,sign,hit
def bindtyped(net,records,bank,charge,guard,discounts):
    a={k:torch.from_numpy(x)for k,x in bank.items()}
    # Linear projection learned from train input typography. No decoded words, role offsets or answer indices.
    projection=torch.linalg.pinv(a['quantity'])@a['lower']
    cuts=[];groups=[];doc=[0]
    assert len(records)==len(discounts)
    for rec,discount in zip(records,discounts):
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
        # Preserve the already inferred segmentation. Only actor evidence changes.
        # Match the scale of the existing V1049 structural argument penalty.
        assert len(sc)==len(discount)
        sc[:,2:4]-=12.*discount[:,None]
        cuts.append(ix)
        last=0
        for stop in ix+[len(sc)-1]:
            groups.append([t[last:stop+1]for t in rec[:3]+[sc]])
            last=stop+1
        doc.append(len(groups))
    assert len(groups)<=5500
    z=[];marks=[];previous=[];ablated=[]
    for i in range(0,len(groups),96):
        guard();batch=groups[i:i+96]
        assert max(len(f[0])for f in batch)<=256
        x,u,lg,sc=[torch.nn.utils.rnn.pad_sequence(t,batch_first=True,padding_value=(-1.e4 if j==3 else 0.))for j,t in enumerate(zip(*batch))]
        features=x
        x=features[:,:,:516]
        mask=(x[:,:,-128:].abs().sum(-1)>0).float()
        charge('bind')
        (slots,act,op,neg),diag=net.bind(x,u,lg,sc,mask[:,None,:],None)
        loc=diag[0].squeeze(1)
        # Exact marginal for two different positions, not two different identities.
        # Lower temperature to avoid blended actor vectors.
        invalid=(features[:,:,516]<0)|(mask==0)
        assert ((~invalid).sum(1)>=2).all()
        loc[:,1:3].masked_fill_(invalid[:,None,:],-1.e5)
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
        sim=(x[:,:,:96]@a['value'].T).amax(2)
        flip=((sim-a['threshold'])*a['scale']).sigmoid()
        p=.5-.5*torch.prod(1.-2.*flip*mask,dim=1)
        previous.append(torch.stack([op[:,0].argmax(1),neg[:,0].argmax(1)],1))
        kind,sign,_=qualify(x,a)
        # Training-discovered operator forms. Regular finite pasts use the older V1049 parity estimator.
        sign=torch.where(kind==0,(p>.5).long(),sign)

        # Absence of a known modal form is weak evidence. Preserve the learned
        # interpretation unless a trained legacy polarity cue competes.
        # Negation shared with the modal lexicon is not itself a veto.
        special=(a['value']@a['centers'][-1])<.95
        veto=((x[:,:,:96]@a['value'][special].T).amax((1,2))>a['threshold'])
        proposed=previous[-1][:,0]
        apply=(kind==0)&(proposed!=0)&~veto
        kind=torch.where(apply,proposed,kind)
        hasneg=(flip*mask).amax(1)>.5
        fallback=torch.where(hasneg,previous[-1][:,1].clamp_min(1),0)
        sign=torch.where(apply,fallback,sign)
        ablated.append(torch.stack([kind,sign],1))
        # Limit progressive evidence to a predicate preceding the inferred transfer.
        # An attributive participle after the transfer is not evidence of an upper event.
        alias=features[:,:,516].long()
        at=torch.arange(x.size(1))[None,:]
        legal=(alias>0)&(at<pos[:,5,None])
        use=legal.sum(1)==1
        normalized=x[:,:,:516].clone()
        normalized[:,:,:96]=torch.where(legal[:,:,None],a['centers'][(alias-1).clamp_min(0)],x[:,:,:96])
        candidate,scope,_=qualify(normalized,a)
        kind=torch.where(use,candidate,kind)
        sign=torch.where(use,scope,sign)
        op=F.one_hot(kind,10).float()
        neg=F.one_hot(sign,3).float()
        act=F.one_hot(act[:,0].argmax(-1),6).float()
        marks.append(pos)
        z.append(torch.cat([q.reshape(len(x),-1)for q in (slots,act,op,neg)],1))
    vec=torch.cat(z)
    assert vec.shape==(len(groups),787)and vec.isfinite().all()
    return vec,torch.cat(marks),np.array(doc),cuts,torch.cat(previous),torch.cat(ablated)
