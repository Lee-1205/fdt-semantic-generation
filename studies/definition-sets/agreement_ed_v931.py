"""V931. Contrast and syntactic reliability gate candidate binding, independent of word identity."""
import torch

def bind(pred,valid,obj,head,affinity,fallback,link,gap,mode):
    sim=affinity[pred]
    pos=torch.arange(pred.shape[1],device=pred.device)[None,:]
    span=(pos[:,:-gap]>obj[:,None])&(pos[:,gap:]<=obj[:,None]+24)&valid[:,gap:]
    strength=sim.amax(-1)
    p=sim.square()
    p=p/p.sum(-1,keepdim=True).clamp_min(1.e-14)
    # Both attribute roles must be filled by distinct senses in this TRAIN task.
    cert=(p[...,0]-p[...,1])
    opposite=(-cert[:,:-gap]*cert[:,gap:]).clamp_min(0.)
    linkfit=link[pred[:,1:1+span.shape[1]]]
    sem=opposite if mode!='syntax' else 1.
    syn=linkfit if mode!='meaning' else 1.
    # Compare confidence in the two roles. Magnitude alone favored frequent non-attributes.
    score=(strength[:,:-gap]*strength[:,gap:]).sqrt()*span
    score=score*torch.exp(-.24*(pos[:,:-gap]-obj[:,None]).clamp_min(0))*sem*syn
    w=(score/score.amax(1,keepdim=True).clamp_min(1.e-14)).pow(6)
    w=w/w.sum(1,keepdim=True).clamp_min(1.e-10)
    pair=torch.stack([torch.einsum('bn,bnc->bc',w,t)for t in (p[:,:-gap],p[:,gap:])],1)
    dist=(pair*head[:,:,None]).sum(1)
    ok=w.amax(1)>0
    return torch.where(ok[:,None],dist,fallback),w.argmax(1),ok
