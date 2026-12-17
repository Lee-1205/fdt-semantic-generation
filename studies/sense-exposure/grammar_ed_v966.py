"""Distributional grammatical roles. All inference arrays numeric, no annotated locations."""
import numpy as np

def neighbors(x,o,idx):
    seg=np.searchsorted(o[1:],idx,side='right')
    for delta in (-1,1,-2,2,-3,3):
        at=idx+delta
        valid=(at>=o[seg]) & (at<o[seg+1])
        at=np.where(valid,at,idx)
        yield np.where(valid,np.where(x[at]!=x[idx],x[at],1),0)

def fit(x,o,sites,classes,label,v,guard):
    # Skip repeated centers. Vocabulary 0 represents a boundary, 1 missing.
    prior=(np.bincount(classes,minlength=40).astype('f')+1)
    prior/=prior.sum()
    pc=np.arange(40)>=26
    pos0=np.array([prior[~pc].sum(),prior[pc].sum()])
    out=dict(prior=prior,label=label)
    for j,obs in enumerate(neighbors(x,o,sites)):
        guard()
        w,iw=np.unique(obs,return_inverse=True)
        ij=iw.reshape(-1).astype(np.int64)*40+classes
        tbl=np.bincount(ij,minlength=len(w)*40).reshape(-1,40)
        totals=tbl.sum(1,keepdims=True)
        pos=np.stack([tbl[:,~pc].sum(1),tbl[:,pc].sum(1)],1)
        # Evidence for grammatical role, then specific class within role.
        rp=np.log((pos+6*pos0)/(totals+6)/pos0)
        cond=prior/pos0[pc.astype(int)]
        rc=np.log((tbl+28*cond)/(pos[:,pc.astype(int)]+28)/cond)
        rp[w==1]=0;rc[w==1]=0
        out['ids%d'%j]=w
        out['w%d'%j]=np.column_stack((rp,rc)).astype('f')
    return out

def posterior(own,logits,n):
    maximum=np.full(n,-np.inf)
    np.maximum.at(maximum,own,logits)
    a=np.exp(logits-maximum[own])
    return (a/np.bincount(own,weights=a,minlength=n)[own]).astype('f')

def route(x,o,ptr,h,raw,kc,z,guard):
    n=len(x)
    assert np.allclose(kc.sum(1),1,atol=.002)
    tag=z['label'][h].astype(int)
    pos=(tag>=26).astype(int);c=np.minimum(tag,39)
    own=np.repeat(np.arange(n),np.diff(ptr))
    assert len(own)==len(tag)
    lex=np.zeros((n,42),'f')
    for j,obs in enumerate(neighbors(x,o,np.arange(n))):
        guard()
        ws=z['ids%d'%j];idx=np.minimum(len(ws)-1,np.searchsorted(ws,obs))
        lex+=z['w%d'%j][idx]*(ws[idx]==obs)[:,None]*[1,.52,.27][j//2]
    part=lex[own,pos]
    cue=np.where(tag<40,lex[own,2+c],0.)
    kc=kc.astype('f')
    kc/=kc.sum(1,keepdims=True)
    prior=z['prior']
    kp=np.stack([kc[:,:26].sum(1),kc[:,26:].sum(1)],1)
    pm=np.array([prior[:26].sum(),prior[26:].sum()])
    ctx=np.clip(np.log((kc[own,c]+.00002)/(kp[own,pos]+.0008)/prior[c]*pm[pos]),-4.,4.)
    ctx=np.where(tag<40,ctx,0.)
    logits=np.log(np.maximum(1.e-27,raw))
    # Shift the contextual evidence for a negative control within the same segment.
    nxt=np.arange(n)+1
    nxt[o[1:]-1]=o[:-1]
    shift=np.clip(np.log((kc[nxt[own],c]+.00002)/(kp[nxt[own],pos]+.0008)/prior[c]*pm[pos]),-4.,4.)
    shift=np.where(tag<40,shift,0.)
    plus=logits+part+.55*cue
    terms=dict(pos=logits+part,local=plus,context=logits+.7*ctx,
      joint=plus+.7*ctx,shift=plus+.7*shift)
    out=dict(raw=raw)
    for key,score in terms.items():
        p=posterior(own,score,n)
        assert np.isfinite(p).all() and np.allclose(np.bincount(own,weights=p,minlength=n),np.diff(ptr)>0)
        out[key]=p
    return out
