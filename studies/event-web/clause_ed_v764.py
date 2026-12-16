"""Map a lexical node to the nearest clausal head on its ancestry. Supervision and evaluation only."""
def owners(row):
    arc=row['arcs'];tags=row['tag'];out=[]
    assert len(arc)==len(tags)
    for j,token in enumerate(arc,1):
        seen=set();i=j
        while 1<=i<=len(arc) and i not in seen:
            seen.add(i);h,r=arc[i-1];pos=tags[i-1][0]
            if h<0 or r<0 or not pos or pos==14:break
            if h==0 or r in (5,26,27,28,29,30,31) or r==23 and pos==6:
                out.append(i-1);break
            i=h
        if len(out)<j:out.append(-1)
    return out

import math, torch
from torch import nn
from torch.nn import functional as F
from event_ed_v748 import Events, cost_terms as base_terms, scales as base_scales

def supervision(rows,base):
    result=torch.full((*base.shape[:2],2),-1,dtype=base.dtype)
    for k,row in enumerate(rows):
        assigned=owners(row)
        up=[]
        for j,v in enumerate(assigned):
            h=row['arcs'][j][0]
            if v>=0:assert assigned[v]==v
            up.append(assigned[h-1] if v==j and 0<h<=len(assigned) else -1)
        result[k,:len(assigned)]=torch.tensor([assigned,up],dtype=base.dtype).T
    return torch.cat((base,result),2)

def cost_terms(a,l,o,t,own,up):
    def ce(z,y):return F.cross_entropy(z.transpose(1,2),y,ignore_index=-1,reduction='none').sum()
    return torch.cat([base_terms(a,l,o,t[:,:,:3]),torch.stack([ce(own,t[:,:,3]),ce(up,t[:,:,4])])])

def scales(t):
    return torch.cat([base_scales(t[:,:,:3]),torch.tensor([.15,.08])/t[:,:,3:].ge(0).sum((0,1)).clamp_min(1)])

class Clause(Events):
    """Token -> latent predicate -> enclosing predicate. No extra decoder fields."""
    def __init__(self,d,L):
        super().__init__(d,L)
        self.enabled=True
        self.node=nn.Linear(256,64*3+1)
        self.mix=nn.Sequential(nn.Linear(384,256),nn.LayerNorm(256),nn.GELU())
        self.enclosing=nn.Linear(256,128)
        self.refine=nn.Linear(256,256)
        self.adjust=nn.Linear(256,2)
        for head in [self.refine,self.adjust]:
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def encode(self,inp,mask,arc,pos):
        a,po,g=super().encode(inp,mask,arc,pos)
        q,k,v,b=self.node(g).split([64,64,64,1],dim=-1)
        # Input arcs are predicted, never the training tree. Single/double hop
        # vicinity is a prior, not a hard boundary on predicate membership.
        invalid=~mask[:,None,:]
        links=a.softmax(-1)[:,:,1:]*mask[:,:,None]
        selfloop=torch.eye(mask.shape[1],device=g.device)[None,:,:]
        near=links+links@links+selfloop
        own=(q@k.transpose(1,2)/8+b.transpose(1,2)+.45*torch.log(.02+near)).masked_fill(invalid,-1e4)
        A=own.softmax(-1)*mask[:,:,None]
        pool=(A.transpose(1,2)@v)/A.sum(1).clamp_min(.1).unsqueeze(-1)
        h=self.mix(torch.cat([g,A@pool,pool],-1))
        q1,k1=self.enclosing(h).chunk(2,-1)
        up=(q1@k1.transpose(1,2)/8+b.transpose(1,2)).masked_fill(invalid | selfloop.bool(),-1e4)
        if not self.enabled:return a,po,g,own,up
        s=A.diagonal(dim1=1,dim2=2).unsqueeze(-1)
        # One model, two soft hypotheses for a possible governor.
        same=A@A.transpose(1,2)
        outer=up.softmax(-1)@A.transpose(1,2)
        w=3*self.adjust(h).tanh()
        bias=(1-s)*w[:,:,:1]*(.02+same).log()+s*w[:,:,1:]*(.02+outer).log()
        delta=F.pad(bias,(1,0)).masked_fill(arc<=-9999,0)
        return a+delta,po,g+self.refine(h),own,up
