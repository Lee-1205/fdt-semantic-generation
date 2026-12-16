"""Interval evidence for supervised dependency learning. No token table, rule or annotation at inference."""
import torch
from torch import nn
from torch.nn import functional as F

def interval(q,k,m,mask):
    # q and k index ordered endpoints, m scores the strictly interior positions.
    # Keep quadratic matrices only. No [B,N,N,K] or [B,N,N,N] allocation.
    m=m*mask.unsqueeze(-1)
    end=m.cumsum(1)
    start=end-m
    ahead=q@(k*start).transpose(1,2) - (q*end)@k.transpose(1,2)
    back=(q*start)@k.transpose(1,2) - q@(k*end).transpose(1,2)
    n=mask.size(1)
    x=torch.arange(n,device=mask.device)
    diff=x[None,:]-x[:,None]
    count=diff.abs()-1
    weight=torch.where(count>0,(count.clamp_min(1)*q.size(-1)).to(q.dtype).rsqrt(),0.)
    return torch.where(diff>0,ahead,back)*weight*mask[:,:,None]*mask[:,None,:]

class Bridge(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.mark=nn.Linear(160,width)
        self.q=nn.Linear(80,width)
        self.k=nn.Linear(80,width)
        nn.init.zeros_(self.k.weight)
        nn.init.zeros_(self.k.bias)
    def forward(self,c,p,mask):
        m=self.mark(torch.cat([c,p],-1)).tanh()
        return interval(self.q(c).tanh(),self.k(p),m,mask)

def distant_loss(arc,mask,y):
    target=y[:,:mask.size(1),0]
    i=torch.arange(1,mask.size(1)+1,device=mask.device)
    eligible=mask & (target>0) & ((target-i).abs()>=5)
    if not eligible.any():return arc.sum()*0
    return F.cross_entropy(arc[eligible],target[eligible])

def test_interval():
    rng=torch.Generator().manual_seed(421)
    q,k,m=[torch.randn(3,9,5,generator=rng,dtype=torch.double,requires_grad=True)for _ in range(3)]
    mask=torch.arange(9)[None]<torch.tensor([[9],[5],[1]])
    out=interval(q,k,m,mask)
    reference=out.new_zeros(out.shape)
    for b,n in enumerate((9,5,1)):
        for i in range(n):
            for j in range(n):
                a,z=sorted((i,j))
                if z>a+1:
                    reference[b,i,j]=(q[b,i]*k[b,j]*m[b,a+1:z].sum(0)).sum()/((z-a-1)*5)**.5
    assert torch.allclose(reference,out,atol=1.e-12,rtol=1.e-12)
    grads=lambda z:torch.autograd.grad(z.square().sum(),(q,k,m))
    for a,b in zip(grads(reference),grads(out)):
        assert torch.allclose(a,b,atol=1.e-11,rtol=1.e-11)
    y=torch.full((3,9,3),-1)
    y[0,:6,0]=torch.tensor([0,7,1,8,1,1])
    a=torch.randn((3,9,10),generator=rng)
    assert torch.equal(distant_loss(a,mask,y),F.cross_entropy(a[0,[1,5]],torch.tensor([7,1])))
    return True
