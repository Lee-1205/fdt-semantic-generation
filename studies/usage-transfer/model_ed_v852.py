"""V852. Context distributions written into persistent fuzzy anchor values.
No saved example, token lookup by noun, gold location or position-specific answer at inference."""
from model_ed_v821 import Sense,unit
from model_ed_v848 import Binder as Prior,vocabulary
from torch.nn import functional as F
import torch,random
from torch import nn

def counts(rows,pairs,permutation,condition):
    # Only the ordered locations of the governing verb and its dependent are available.
    assert len(rows)==len(pairs)==len(permutation)==512
    assert sorted(permutation)==list(range(512))
    vv=[s[i] for s,(i,j) in zip(rows,pairs)]
    nnids=[s[j]for s,(i,j) in zip(rows,pairs)]
    ids=sorted(set(nnids));verbs=sorted(set(vv))
    assert len(ids)==64 and len(verbs)==20 and not set(ids)&set(verbs)
    assert all(5060 not in s for s in rows)
    indices=list(range(len(rows)))
    if condition=='mixed':indices=permutation
    if condition=='inverse':indices=[i^8 if i>=192 else i for i in indices]
    assert sorted(indices)==list(range(512))
    C=torch.zeros(len(ids),len(verbs),dtype=torch.float64)
    for i,j in enumerate(indices):
        C[ids.index(nnids[j]),verbs.index(vv[i])]+=1
    assert (C.sum(-1)==8).all() and C.max()==1
    # Center within predicate. Frequent shared contexts are downweighted.
    fr=C.mean(0)
    C=(C-fr)/fr.sqrt()
    return ids,verbs,C

class Binder(Prior):
    def __init__(self,initial,arm):
        super().__init__(initial,arm)
        self.V.requires_grad_(False)
        self.register_buffer('context_values',torch.zeros(1024,20))
        self.usage=nn.Linear(20,128,bias=False)
        self.formgate=nn.Linear(128,1)
        self.readiness=nn.Linear(128,1)
    def static(self,embedding):
        form=self.res(self.form(embedding.float()*11.))
        lex=unit(self.q(form+self.mlp(form)))
        top,ix=(lex@unit(self.K).T).topk(8,-1)
        return ix,(14.*top).softmax(-1)
    @torch.no_grad()
    def induce(self,table,ids,C):
        # Ridge write on a 64 x 1024 fuzzy membership matrix. Only 1024x20 remains.
        ix,w=self.static(table[ids].half())
        A=torch.zeros(len(ids),1024,dtype=torch.float64)
        A.scatter_(-1,ix.cpu(),w.double().cpu())
        gram=A@A.T+.04*torch.eye(len(ids),dtype=torch.float64)
        values=A.T@torch.linalg.solve(gram,C)
        assert values.isfinite().all()
        self.context_values.copy_(values)
        return float(((A@values-C)**2).mean())
    def forward(self,x,mask):
        _,kp,kc,ix,wt,*_=self.encode(x,mask)
        # Persistent lexical reading and sentence-specific reading are separate.
        static,mass=self.static(x[...,1536:])
        raw=mass.unsqueeze(-2)@self.context_values[static]
        evidence=raw.squeeze(-2)
        learned=self.usage(evidence)
        z=unit(kp+kc)
        combined=unit(z+learned)
        noun=self.noun(combined)
        p=combined.shape[1]
        positions=torch.arange(p,device=z.device)
        gap=positions[None,:]-positions[:,None]
        edge=2.*unit(self.dep(z))@unit(self.gov(z)).transpose(1,2)
        edge=edge+self.biaspos(gap.clamp(-16,16)+16).squeeze(-1)-.5*gap.abs()
        edge=edge+noun.log_softmax(-1)[:,:,:2].logsumexp(-1)[:,None,:]
        valid=(gap!=0)[None]&mask[:,None,:]
        edge=edge.masked_fill(~valid,-1e4)
        alpha=edge.softmax(-1)*valid
        msg=alpha@noun.softmax(-1)
        private=self.local(z)
        # Gate sees lexical Kp, sentence state and confidence that an eligible noun was found.
        lex=unit((mass.unsqueeze(-2)@unit(self.V)[static]).squeeze(-2))
        gate=self.gate(z)+self.formgate(lex)+self.readiness(alpha@combined)
        gate=gate.squeeze(-1)+msg[:,:,:2].sum(-1).clamp_min(1.e-8).log()
        return noun,edge,gate,self.express(msg),msg,private,ix,wt,kp,kc,evidence
def schedule():
    r=random.Random(852);order=[]
    for _ in range(12):
        cols=[]
        for lo,hi in [(0,192),(192,576),(576,672),(672,720),(720,768)]:
            q=list(range(lo,hi));r.shuffle(q)
            cols.append([q[i:i+(hi-lo)//24]for i in range(0,len(q),(hi-lo)//24)])
        order+=[sum(parts,[]) for parts in zip(*cols)]
    assert len(order)==288 and all(len(b)==32 for b in order)
    for i in range(0,len(order),24):assert sorted(sum(order[i:i+24],[]))==list(range(768))
    return order
