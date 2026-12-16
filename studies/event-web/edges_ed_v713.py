"""Encoder-only feature recovery V713: UTF-8 edge fragments, no training profiles.
The output graph schema, frozen semantic vectors and word realization are unchanged."""
import hashlib,torch
from torch import nn
from torch.nn import functional as F
from text_ed_v598 import norm
from raw_ed_v710 import inputs_unassisted,advance_input
N=2048
def features(t):
    w=norm(t)
    def slot(u):return int.from_bytes(hashlib.blake2s(u.encode(),digest_size=4).digest(),'little')%N
    return [0 if len(w)<k else 1+(4*j+k-1)*N+slot(w[-k:] if j else w[:k])
            for j in (0,1)for k in range(1,5)]
def create(texts,net,prior,charge):
    u=inputs_unassisted(texts,net,prior,charge)
    u.edges=torch.tensor([[0]*8]+[features(t)for t in u.terms],dtype=torch.long)
    return u
def edges(groups,ix,sizes,n):
    out=[];offset=0
    for u,idx,w in zip(groups,ix.split([64,48,12]),sizes,strict=True):
        v=u.rows[idx-offset,:n]
        out.append(u.edges[F.pad(v,(0,n-v.size(1)))])
        offset+=w
    return torch.cat(out)
class Shape(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge=nn.Embedding(8*N+1,40,padding_idx=0,_weight=torch.zeros(8*N+1,40))
    def forward(self,x,mask,f):
        assert not x[:,:,70:].count_nonzero() and f.shape==(*mask.shape,8)
        assert torch.equal(f.ne(0).any(-1),mask)
        z=self.edge(f).sum(-2)*1.6
        # Same 17 + 23 probability dimensions used by the frozen backbone.
        a,b=z.split([17,23],-1)
        u=torch.cat((torch.exp(a.log_softmax(2)*.5),torch.exp(b.log_softmax(2)*.5)),2)
        return torch.cat((x[:,:,:70],u*mask.unsqueeze(2)),2),z
def cost(z,train_labels):
    losses=[]
    for a,y in zip(z.split([17,23],-1),train_labels[:,:z.size(1),:2].unbind(2),strict=True):
        losses.append(F.cross_entropy(a.transpose(1,2),y-1,ignore_index=-1))
    return sum(losses)
