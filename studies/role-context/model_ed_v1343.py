"""V1343. Partial argument supervision with matched random initialization.
Null is a fixed additional logit (0). No extra encoder parameters, no
conditioning on labels, no change to the full event score at inference."""
import torch
from torch.nn import functional as F
from model_ed_v1146 import Binding,objective as paired,predict as original

def targets(t,o):
    # Labels are local UD indices. The role loss is defined only at VERB loci.
    import numpy as np
    assert t.shape==(177184,5) and np.diff(o).sum()==len(t)
    start=np.repeat(o[:-1],np.diff(o))
    u=np.arange(len(t));v=t[:,4]==15
    assert ((t[:,2]>=-1)&(t[:,2]<np.repeat(np.diff(o),np.diff(o)))).all()
    out=np.full((len(t),2),-1,dtype=np.int64)
    for k,key in enumerate((36,40)):
        s=u[(t[:,3]==key)&(t[:,2]>=0)]
        head=start[s]+t[s,2];s=s[v[head]];head=start[s]+t[s,2]
        assert len(head)==len(np.unique(head)) and (s!=head).all()
        out[head,k]=s-start[s]
    paired_mask=(out>=0).all(1)
    assert np.array_equal(paired_mask,t[:,0]>=0)
    assert np.array_equal(out[paired_mask],t[paired_mask,:2])
    assert np.bincount(((out[:,0]>=0)*2+(out[:,1]>=0))[v]).tolist()==[5425,3884,5620,4676]
    return np.column_stack([t,out])
def objective(out,mask,t,arm):
    # Retain the paired objective identically for both arms.
    total,parts=paired(out,mask,t[:,:,:5],'tree')
    tag=t[:,:,4];valid=mask&(tag==15)
    codes=t[:,:,5:7]
    extra=valid&(t[:,:,0]<0)
    y=out[1].transpose(1,2)
    def loss(logits,choice,sel):
        z=F.cross_entropy(logits.reshape(-1,logits.size(-1)),choice.masked_fill(~sel,-100).reshape(-1),ignore_index=-100,reduction='sum')
        return z/sel.sum().clamp_min(1)
    observed=loss(y,codes,extra.unsqueeze(-1)&(codes>=0))
    null=torch.zeros_like(observed)
    if arm=='null':
        # Binary mass assigned to a real token vs. the null reference.
        # Decomposes extended-softmax NLL into presence and conditional CE.
        mass=y.logsumexp(-1)
        penalty=F.softplus(torch.where(codes>=0,-mass,mass))
        null=(penalty*valid.unsqueeze(-1)).sum()/(2*valid.sum()).clamp_min(1)
    else:assert arm=='partial'
    return total+observed+null,torch.cat([parts,torch.stack([observed,null]).detach()])
def predict(out,mask):
    z=original(out,mask)
    z['present']=out[1].logsumexp(-1).transpose(1,2)[mask]
    return z
