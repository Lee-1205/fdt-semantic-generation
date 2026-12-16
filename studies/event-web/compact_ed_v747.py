"""Low-memory training of the same 15 independent blocks. No retrieval, no target input."""
import torch
from torch import nn
from collections import defaultdict

class Remat(torch.autograd.Function):
    # Recompute a pure deterministic span. Pass all parameters explicitly to autograd.
    @staticmethod
    def forward(ctx,fn,x,*weights):
        ctx.fn=fn
        ctx.save_for_backward(x,*weights)
        return fn(x)
    @staticmethod
    def backward(ctx,grad):
        x,*weights=ctx.saved_tensors
        with torch.enable_grad():
            h=x.detach().requires_grad_(True)
            result=ctx.fn(h)
        return (None,*torch.autograd.grad(result,(h,*weights),grad))

def run(blocks,x,m,c,s,remat):
    for j in range(0,len(blocks),3):
        group=tuple(blocks[j:j+3])
        def span(z,group=group):
            for layer in group:z=layer(z,m,c,s)
            return z
        if remat and torch.is_grad_enabled():
            x=Remat.apply(span,x,*(p for layer in group for p in layer.parameters()))
        else:x=span(x)
    return x

class Compact:
    # Pack K_C once, in FP32. Indices into the active positions are internal to E.
    def __init__(self,u):
        self.rows=u.rows
        self.edges=u.edges
        self.codes=u.codes
        self.shape=u.shape
        mask=self.rows.ne(0)
        self.context=torch.cat((u.values.new_zeros(1,32),u.values[mask]),0)
        self.ptr=mask.flatten().cumsum(0,dtype=torch.int32).view_as(mask)*mask
    def get(self,ids):
        z=self.rows[ids];n=int(z.ne(0).sum(1).max());z=z[:,:n]
        return torch.nn.functional.pad(torch.cat((self.codes[z,:32],self.context[self.ptr[ids,:n]],self.shape[z]),2),(0,40)),z.ne(0)

def trimmed(u):
    z=Compact(u)
    for i in range(0,len(z.rows),128):
        ix=slice(i,i+128)
        assert all(torch.equal(a,b)for a,b in zip(z.get(ix),u.get(ix)))
    return z

def rounded(a):
    # Random low 16 bits of the discarded mantissa, unbiased between adjacent BF16 values.
    assert a.is_contiguous()and a.dtype==torch.float32
    raw=a.view(torch.int32)
    raw.add_(torch.randint(65536,a.shape,dtype=torch.int32,device=a.device)).bitwise_and_(-65536)
    return a.to(torch.bfloat16)

class Update:
    # FP32 factored second moments and per-matrix RMS clipping for BF16 linear layers.
    # AdamW for the small FP32 heads, lift and normalization vectors.
    def __init__(self,lower,higher):
        self.param_groups=[dict(params=q,lr=0.,step=0) for q in [lower,higher]]
        self.state=defaultdict(dict)
    def state_dict(self):
        idx={id(t):i for i,t in enumerate(t for g in self.param_groups for t in g['params'])}
        return dict(state={idx[id(k)]:v for k,v in self.state.items()},
                    param_groups=[dict(g,params=[idx[id(t)]for t in g['params']])for g in self.param_groups])
    def load_state_dict(self,z):
        assert len(z['state'])==sum(len(g['params'])for g in self.param_groups)
        for g,h in zip(self.param_groups,z['param_groups'],strict=True):
            for i,t in zip(h['params'],g['params'],strict=True):
                self.state[t]={n:v.to(t.device)for n,v in z['state'][i].items()}
            g.update(lr=h['lr'],step=h['step'])
    def zero_grad(self,set_to_none=True):
        for g in self.param_groups:
            for t in g['params']:t.grad=None
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            g['step']+=1
            for t in g['params']:
                self.one(t,g['step'],g['lr'])
    def one(self,t,k,lr):
        s=self.state[t];grad=t.grad.float()
        if t.dtype==torch.bfloat16:
            assert t.ndim==2
            if not s:s.update(r=grad.new_zeros(t.size(0)),c=grad.new_zeros(t.size(1)))
            sq=grad.square()
            s['r'].lerp_(sq.mean(1),k**(-.8))
            s['c'].lerp_(sq.mean(0),k**(-.8))
            del sq
            r=(s['r']/s['r'].mean().clamp_min(1e-30)).clamp_min_(1e-12).rsqrt_()
            grad.mul_(r[:,None]).mul_(s['c'].clamp_min(1e-24).rsqrt_()[None])
            normal=(torch.linalg.vector_norm(grad)/grad.numel()**.5).clamp_min_(1.)
            u=t.float().mul_(1.-.01*lr).add_(grad.div_(normal),alpha=-lr)
            t.copy_(rounded(u))
        else:
            assert t.dtype==torch.float32
            if not s:s.update(m=torch.zeros_like(t),v=torch.zeros_like(t))
            s['m'].lerp_(grad,.1);s['v'].mul_(.999).addcmul_(grad,grad,value=.001)
            den=(s['v']/(1.-.999**k)).sqrt_().add_(1e-8)
            t.mul_(1.-.01*lr).addcdiv_(s['m'],den,value=-lr/(1.-.9**k))

def verify_recompute(model):
    q=torch.randn(2,7,model.lift[0].out_features,dtype=torch.bfloat16).requires_grad_()
    m=torch.ones(2,7,dtype=torch.bool);m[1,-2:]=False
    c=torch.randn(7,128,dtype=q.dtype);s=torch.randn_like(c)
    def once(flag):
        z=run(model.layers,q,m,c,s,flag)
        return (z,*torch.autograd.grad(z.float().square().mean(),(q,*model.layers.parameters())))
    a,b=once(True),once(False)
    assert all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
    t=torch.full((100000,),1.00390625)
    mid=rounded(t).float()
    assert abs(float((mid>1.).float().mean())-.5)<.012 and set(mid.unique().tolist())=={1.,1.0078125}
    return True
