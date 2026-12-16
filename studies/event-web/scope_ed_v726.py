"""V726. Encoder-internal scope for predicted leaf adverbs. No source passed to D."""
import torch
from torch import nn
class Scope(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(52,24),nn.Tanh(),nn.Linear(24,1))
    def forward(self,x):return self.net(x).squeeze(-1)
def features(arc,rel,pos,x,index):
    # Context shared with first-pass parser. No labels, lexical table or answer features.
    p=pos.softmax(2);r=rel.softmax(2);h=arc.softmax(2)
    u=[]
    for b,a,i in index:
        assert a!=i and 0<abs(a-i)<=4 and torch.isfinite(x[b,a,:32]).all()
        d=i-a;w=h[b,a,1:]
        head=w@p[b];nh=h[b,i,1:]@p[b]
        floats=x.new_tensor([d==1,d==-1,d>0,abs(d)/4,a==0,i==0,
                            1. if a==0 else float(p[b,a-1,6]),
                            float(p[b,a+1,6]) if a+1<p.size(1) and x[b,a+1,:32].any() else 0.])
        pars=torch.stack((w[i],w.max(),head[1],head[6],head[10],nh[1],
                          p[b,a,4],p[b,i,10],r[b,a,10],r[b,i,12],r[b,a,9],p[b,a,8]))
        u.append(torch.cat([floats,pars,x[b,a,:32]*2.]))
    return torch.stack(u)if u else x.new_empty((0,52))
def trial_pairs(meta,pending):
    for i in pending:
        for j,a in enumerate(meta['ids']):
            if 0<abs(a-i)<=4 and meta['pos'][j]==4 and meta['types'][j]==10:
                yield (a,i)
def apply(meta,scored,mode):
    """Only retarget an unambiguous child of a verb to a numeric modifier.
    No edge directions, child types or lexical concepts invented on the D side.
    """
    assert mode in ('same','prior','learned')
    ids=meta['ids'];pos=meta['pos'];rel=meta['types'];h=list(meta['heads'])
    for a,i,prob in scored:
        j=ids.index(a);k=ids.index(i)
        if sum(aa==a for aa,ii,p in scored)!=1:continue
        if j+1 in h or not h[j] or pos[h[j]-1]!=6:continue
        if pos[k]!=10 or rel[k]!=12 or pos[j]!=4 or rel[j]!=10:continue
        if (mode=='learned'and prob>=.60)or(mode=='prior'and i-a==1):
            h[j]=k+1
    return dict(meta,heads=h)
