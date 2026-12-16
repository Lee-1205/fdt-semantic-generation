"""V784. OpenAI BPE -> bidirectional context -> sparse prior and sentence memory -> parallel readout."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from compact_ed_v747 import run,Update
from event_ed_v748 import Layer

VOCAB=199998
class Codec(nn.Module):
    def __init__(self,d=1536,depth=14,vocab=VOCAB):
        super().__init__()
        self.table=nn.Parameter(torch.empty(vocab,128,dtype=torch.bfloat16))
        nn.init.normal_(self.table,std=.09)
        self.lift=nn.Sequential(nn.Linear(128,d),nn.LayerNorm(d))
        self.layers=nn.ModuleList(Layer(d) for _ in range(depth))
        self.out=nn.LayerNorm(d)
        self.bind=nn.Linear(d,256)
        self.anchors=nn.Parameter(torch.randn(1024,128))
        self.prior=nn.Parameter(torch.randn(1024,128))
        self.context=nn.Linear(d,128)
        self.decode=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,384),nn.GELU(),nn.Linear(384,128))
        self.syntax=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,256),nn.GELU())
        self.dep=nn.Linear(256,128)
        self.gov=nn.Linear(256,128)
        self.root=nn.Linear(256,1)
        self.pos=nn.Linear(256,18)
        self.relation=nn.Linear(256,45)
        # The reader reasons over the slots, then conditions relation labels on the
        # soft governor and direction. No supplied parses or word boundaries.
        self.link=nn.Sequential(nn.Linear(256*3+2,256),nn.GELU(),nn.Linear(256,45))
        self.recontext=nn.ModuleList(Layer(256) for _ in range(2))
        self.rescale=nn.LayerNorm(256)
        self.distance=nn.Linear(256,33)
        nn.init.zeros_(self.distance.weight);nn.init.zeros_(self.distance.bias)
        nn.init.zeros_(self.link[-1].weight);nn.init.zeros_(self.link[-1].bias)

    def encode(self,ids,mask):
        # All contextualization is inside E. No word forms, answer or parse supplied.
        lexical=F.embedding(ids,self.table).float()
        x=self.lift(lexical*11).bfloat16()
        t=torch.arange(mask.size(1),device=mask.device)[:,None]
        phase=(t*torch.exp(-math.log(10000.)*torch.arange(64,device=mask.device)/64)).repeat(1,2)
        x=run(self.layers,x,mask,phase.cos().bfloat16(),phase.sin().bfloat16(),self.training)
        h=self.out(x.float())
        q,v=self.bind(h).chunk(2,-1)
        q=F.normalize(q+lexical*11,dim=-1)
        score=q@F.normalize(self.anchors,dim=-1).T
        top,ix=score.topk(8,-1)
        weights=(top*18).softmax(-1)*mask.unsqueeze(-1)
        rho=torch.zeros_like(score).scatter(-1,ix,weights)
        kp=rho@self.prior
        # Independent denominators per sentence, no carry between rows.
        values=torch.cat([v,self.context(h)],-1)
        slots=(rho.transpose(1,2)@values)/rho.sum(1).unsqueeze(-1).clamp_min(1e-6)
        kc=rho@slots
        return kp,kc,ix,weights

    def read(self,kp,kc,mask):
        z=torch.cat((kp,kc),-1)
        pred=F.normalize(self.decode(z),dim=-1)
        n=z.size(1)
        t=torch.arange(n,device=z.device)
        phase=(t[:,None]*torch.exp(-math.log(10000.)*torch.arange(64,device=z.device)/64)).repeat(1,2)
        g=self.syntax(z)
        g=self.rescale(run(self.recontext,g.bfloat16(),mask,phase.cos().bfloat16(),phase.sin().bfloat16(),self.training).float())
        edge=(self.dep(g)@self.gov(g).transpose(1,2))/math.sqrt(128)
        edge=edge.masked_fill(~mask[:,None,:] | torch.eye(mask.shape[1],dtype=torch.bool,device=mask.device),-1e4)
        distance=t[None,:]-t[:,None]
        # The model learns signed relative biases, with overflow at +/-16.
        bias=self.distance(g).gather(2,(16+distance.clamp(-16,16)).expand(len(g),-1,-1))
        arcs=torch.cat([self.root(g),edge+bias],-1)
        weights=arcs.softmax(-1)
        expected=weights[:,:,1:]@g
        direction=(weights[:,:,1:]*distance.sign()).sum(-1,keepdim=True)
        feat=torch.cat([g,expected,g*expected,direction,weights[:,:,:1]],-1)
        return pred,arcs,self.relation(g)+self.link(feat),self.pos(g)

    def logits(self,pred):
        return F.linear(pred.bfloat16(),self.table).float()*44

def optimizer(net):
    params=list(net.named_parameters())
    lo=[t for n,t in params if n.startswith(("layers.","recontext."))]
    hi=[t for n,t in params if not n.startswith(("layers.","recontext."))]
    assert len(lo)+len(hi)==len(params) and all(t.requires_grad for n,t in params)
    return SmallPeak(lo,hi)

def pieces(ix,lengths,cap=512):
    start=0
    while start<len(ix):
        end=start+1
        n=lengths[ix[start]]
        while end<len(ix) and (end-start+1)*max(n,lengths[ix[end]])<=cap:
            n=max(n,lengths[ix[end]]);end+=1
        assert n<=cap
        yield ix[start:end],n
        start=end

def order_for(lengths):
    import random
    rng=random.Random(1623)
    result=[]
    for _ in range(2):
        ids=list(range(len(lengths)));rng.shuffle(ids);ids.sort(key=lengths.__getitem__)
        groups=[ids[j:j+124] for j in range(0,len(ids),124)]
        rng.shuffle(groups)
        assert len(groups)==196 and all(len(g)==124 for g in groups)
        result+=groups
    return result

def backward_batch(model,ids,mask,t,scale):
    kp,kc,ix,w=model.encode(ids,mask)
    pred,a,r,pos=model.read(kp,kc,mask)
    def ce(z,y):return F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-1,reduction="none").view_as(y)
    h,role,tag=t.unbind(-1)
    far=(h>0)&((h-torch.arange(1,mask.size(1)+1,device=h.device)).abs()>=5)
    dep=ce(a,h)
    loss=torch.stack([dep.sum(),ce(r,role).sum(),ce(pos,tag).sum(),dep[far].sum()])
    term=(loss*scale[1:]).sum()
    # Exact softmax over every ordinary BPE id, without a vocabulary selected from TRAIN.
    # Accumulate the readout derivative in tiles to bound peak memory on 16 GiB cards.
    inputs=pred[mask]
    y=ids[mask]
    tok=term.detach().new_zeros(())
    grad=[]
    for block,label in zip(inputs.split(32),y.split(32),strict=True):
        z=block.detach().requires_grad_(True)
        value=F.cross_entropy(model.logits(z),label,reduction='sum')
        (value*scale[0]).backward()
        grad.append(z.grad)
        tok+=value.detach()
    torch.autograd.backward((term,inputs),(None,torch.cat(grad)))
    return torch.cat((tok.reshape(1),loss.detach()))

class SmallPeak(Update):
    """Compute the same factored update for the tied table in row tiles."""
    def one(self,t,k,lr):
        if t.ndim!=2 or t.size(0)!=VOCAB:
            return super().one(t,k,lr)
        from compact_ed_v747 import rounded
        state=self.state[t]
        if not state:state.update(r=t.new_zeros(VOCAB,dtype=torch.float32),c=t.new_zeros(t.size(1),dtype=torch.float32))
        blocks=[slice(j,j+16384) for j in range(0,VOCAB,16384)]
        col=torch.zeros_like(state['c'])
        for i in blocks:
            sq=t.grad[i].float().square_()
            state['r'][i].lerp_(sq.mean(1),k**(-.8))
            col.add_(sq.sum(0))
        del sq
        state['c'].lerp_(col/VOCAB,k**(-.8))
        r=(state['r']/state['r'].mean().clamp_min(1e-30)).clamp_min_(1e-12).rsqrt_()
        c=state['c'].clamp_min(1e-24).rsqrt_()
        def g(i):return t.grad[i].float().mul_(r[i,None]).mul_(c[None])
        norm=(torch.stack([g(i).square_().sum()for i in blocks]).sum()/t.numel()).sqrt_().clamp_min_(1.)
        for i in blocks:
            t[i].copy_(rounded(t[i].float().mul_(1.-.01*lr).add_(g(i).div_(norm),alpha=-lr)))
