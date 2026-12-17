"""V937. Continuous input and frozen role binding. Decoder sees only the semantic state."""
import torch
from torch.nn import functional as F
def route(state,codec,f,valid,relative):
    # Anchor the event by the original model's soft object selection.
    N=valid.shape[1]; device=codec.device
    seg=(f[:,:,0]>.5).long().cumsum(-1)
    # Relative scope via the last complete statement (all TRAIN query sites).
    # Input-only soft pointer, with no comparison of token ids.
    last=seg.gather(1,(valid.sum(1)-2).clamp_min(0)[:,None])
    query=(seg==last)&valid
    scores=state['tag'].log_softmax(-1)
    def attend(k):
        return (4*scores[:,:,k]).masked_fill(~query,-1.e6).softmax(-1)
    q=F.normalize(attend(7)[:,None]@codec,dim=-1)
    sim=(codec*q).sum(-1)
    score=(36*sim+.5*scores[:,:,4].clamp_min(-8)).masked_fill(~((seg<last)&valid),-1.e6)
    key=score.softmax(-1)
    obj=key.argmax(1,keepdim=True)
    head=(attend(8)[:,None]@state['point'].softmax(-1)).squeeze(1)
    prob=(scores[:,:,9]-torch.logsumexp(scores[:,:,[0,1,2,3,4,5,6,7,8,10]],-1)).masked_fill(~query,-1.e6)
    neg=(torch.logsumexp(prob*1.5,dim=1)/1.5-1.5).sigmoid()
    pos=torch.arange(N,device=device)[None,:]
    core=(seg==seg.gather(1,obj))&valid&(pos!=obj)
    prev=F.pad(f[:,:-1,2:9],(0,0,1,0))
    nxt=F.pad(f[:,1:,9:16],(0,0,0,1))
    cue=torch.maximum(prev,nxt).transpose(1,2)[:,:4]*core[:,None,:]
    # Only assign a role by local evidence if unique. Preserve the neural fallback.
    rel=(pos-obj).clamp(-16,16)+16
    cue=cue*(cue>.5)
    cue=torch.maximum(cue,(relative[4].T[rel].transpose(1,2)==1).to(cue)*core[:,None,:])
    # Learn adjacent cues from surface context; infer remaining role probabilities
    # using the addressed object and the original prediction logits.
    bias=state['relative'][:4,((pos-obj).clamp(-24,24)+24)].transpose(0,1)
    bias=bias-.65*(pos-obj).abs().clamp_max(32).float()[:,None,:]
    a=(2.5*scores[:,:,:4].transpose(1,2)+bias).masked_fill(~core[:,None,:],-1.e5).softmax(-1)
    unique=(cue>0).sum(-1,keepdim=True)==1
    role=torch.where(unique,cue/cue.sum(-1,keepdim=True).clamp_min(1.e-8),a)
    slots=torch.cat([role@codec,key[:,None,:]@codec],1)

    return slots,head,neg,obj[:,0],attend(7).argmax(-1),role.argmax(-1)

def bind(f,valid,obj,head,fallback,k=16,mode="joint",gap=2):
    sim=f[:,:,k:k+2]
    pos=torch.arange(f.shape[1],device=f.device)[None,:]
    span=(pos[:,:-gap]>obj[:,None])&(pos[:,gap:]<=obj[:,None]+24)&valid[:,gap:]
    strength=sim.amax(-1)
    p=sim.square()
    p=p/p.sum(-1,keepdim=True).clamp_min(1.e-14)
    # Both attribute roles must be filled by distinct senses in this TRAIN task.
    cert=(p[...,0]-p[...,1])
    opposite=(-cert[:,:-gap]*cert[:,gap:]).clamp_min(0.)
    linkfit=f[:,1:1+span.shape[1],1]
    sem=opposite if mode!='syntax' else 1.
    syn=linkfit if mode!='meaning' else 1.
    # Compare confidence in the two roles. Magnitude alone favored frequent non-attributes.
    score=(strength[:,:-gap]*strength[:,gap:]).sqrt()*span
    score=score*torch.exp(-.24*(pos[:,:-gap]-obj[:,None]).clamp_min(0))*sem*syn
    w=(score/score.amax(1,keepdim=True).clamp_min(1.e-14)).pow(6)
    w=w/w.sum(1,keepdim=True).clamp_min(1.e-10)
    pair=torch.stack([torch.einsum('bn,bnc->bc',w,t)for t in (p[:,:-gap],p[:,gap:])],1)
    dist=(pair*head[:,:,None]).sum(1)
    ok=score.amax(1)>1.e-7
    return torch.where(ok[:,None],dist,fallback),w.argmax(1),ok
