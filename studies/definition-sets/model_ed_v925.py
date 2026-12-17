"""V925. Contrastive transfer, per-occurrence inputs only. No spelling id, class,
sense index or reference vector is supplied to the forward path."""
import torch
from torch import nn
from torch.nn import functional as F

class Sense(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.local=nn.Linear(160,96,bias=False)
        self.topic=nn.Linear(605,96,bias=False)
        self.address=nn.Linear(64,96,bias=False)
        self.members=nn.Parameter(torch.randn(1567,96)*.045)
        self.project=nn.Sequential(nn.LayerNorm(96),nn.Dropout(.18),nn.Linear(96,64,bias=False))
    def forward(self,feat,topic,leaf,mass,mode='normal'):
        prior,ctx=feat.float().split([64,160],-1)
        # Residual pathway preserved for separate readout and evaluation.
        key=self.address(F.normalize(prior,dim=-1))
        x=self.local(F.normalize(ctx,dim=-1))
        if mode!='no_topic':x=x+self.topic(topic.float())
        v=(F.embedding(leaf.long(),self.members)*mass.float().unsqueeze(-1)).sum(1)
        if mode=='rotate':v=v.roll(1,0)
        beta=0. if self.arm=='continuous' or mode=='no_sets' else .60
        x=x+beta*v
        return F.normalize(self.project(x*(1.+.5*torch.tanh(key*6.))),dim=-1)

def contrast(z):
    # All rows have the same spelling, lemma and coarse class within each triple.
    q,a,b=z.view(-1,3,z.size(-1)).unbind(1)
    d=(q*(a-b)).sum(1)
    return F.softplus(-5*d).mean(),d
