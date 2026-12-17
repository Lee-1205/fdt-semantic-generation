"""V996. Source-free center prediction through a 96-dimensional fuzzy contextual state."""
import torch
from torch import nn
import torch.nn.functional as F

class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Embedding(20308,96,padding_idx=0)
        nn.init.normal_(self.input.weight,0.,.12)
        with torch.no_grad():self.input.weight[0].zero_()
        self.gate=nn.Parameter(torch.zeros(10,96))
        self.norm=nn.LayerNorm(96)
        self.out=nn.Linear(96,20307)
    def encode(self,ids):
        # Only neighbor tokens are accepted. Missing positions contribute exactly zero.
        w=ids.new_tensor([.38,.44,.53,.68,1,1,.68,.53,.44,.38],dtype=torch.float32)
        z=self.input(ids)*(1+torch.tanh(self.gate))*w[:,None]
        return self.norm(z.sum(1))
    def forward(self,ids):
        return self.out(self.encode(ids))

def window(x,left,right,at):
    d=at.new_tensor([-5,-4,-3,-2,-1,1,2,3,4,5])
    b=(at[:,None]+d).clamp(0,len(x)-1)
    legal=(d>=-left[at,None].long()) & (d<=right[at,None].long())
    z=x[b].long()
    return torch.where(legal&(z!=x[at,None]),z,0)
