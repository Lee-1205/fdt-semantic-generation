"""Frozen EWT fuzzy encoder + learned dependency graph, unordered packet, frozen lexical readout."""
import torch
from torch import nn
from torch.nn import functional as F
import math
from graph_ed_v604 import TYPES,tree,Grammar
from web_ed_v602 import Inputs,Frozen,Usage
from role_ed_v601 import eligible,Projection,rep

class Links(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix=nn.Sequential(nn.Linear(110+80+42+6,112),nn.LayerNorm(112),nn.GELU())
        self.local=nn.ModuleList([nn.Sequential(nn.LayerNorm(112),nn.Linear(112,112)) for _ in range(2)])
        self.conv=nn.ModuleList([nn.Conv1d(112,112,3,padding=d,dilation=d)for d in (1,2)])
        self.norm=nn.LayerNorm(112)
        self.head=nn.Linear(112,80)
        self.dep=nn.Linear(112,80)
        self.val=nn.Linear(112,48)
        self.null=nn.Linear(112,1)
        self.offset=nn.Embedding(49,16)
        self.bias=nn.Linear(112,16)
        self.rel=nn.Sequential(nn.Linear(112+48+16,96),nn.GELU(),nn.Dropout(.12),nn.Linear(96,len(TYPES)))
        self.pos=nn.Linear(112,18)

    def forward(self,x,mask,base):
        ptr,_,tag,z=base
        a,b=tag.split([18,24],-1)
        u=self.mix(torch.cat([x,z,a.softmax(2),b.softmax(2),ptr.softmax(1)[:,1:]],2))
        n=mask.size(1)
        for pre,conv in zip(self.local,self.conv):
            v=pre(u)*mask[:,:,None]
            u=u+F.dropout(F.gelu(conv(v.transpose(1,2)).transpose(1,2)),.14,self.training)
        u=self.norm(u)
        k=torch.arange(n)
        delta=k[None,:]-k[:,None]
        relative=self.offset(24+delta.clamp(-24,24))
        relscores=torch.einsum('bik,ijk->bij',self.bias(u),relative)
        arcs=self.dep(u)@self.head(u).transpose(1,2)/math.sqrt(80)+relscores
        arcs=arcs.masked_fill(~mask[:,None,:]|delta.eq(0)[None],-1e4)
        arcs=torch.cat((self.null(u)+.35*ptr[:,1:,0:1],arcs),2)
        attention=arcs.softmax(2)[:,:,1:]
        h=attention@self.val(u)
        offsets=torch.einsum('bij,ijk->bik',attention,relative)
        return arcs,self.rel(torch.cat((u,h,offsets),2)),self.pos(u)

def objective(pred,labels):
    arc,rel,pos=pred
    a,b,c=labels[:,:arc.size(1)].unbind(2)
    ce=lambda x,y:F.cross_entropy(x.transpose(1,2),y,ignore_index=-1)
    loss=ce(arc,a)+ce(rel,b)+.25*ce(pos,c)
    correct=((arc.argmax(-1)==a)&(rel.argmax(-1)==b)&(a>=0)).sum()
    return loss,correct

def tag_tensor(data):
    return nn.utils.rnn.pad_sequence([torch.tensor([[a,b,c or -1]for (a,b),(c,_,_)in zip(r['arcs'],r['tag'],strict=True)]) for r in data],batch_first=True,padding_value=-1)

def features(data):
    data.safe=torch.tensor([False]+[eligible(u)for u in data.terms])
    data.lex=torch.tensor([False]+[any(c.isalnum()for c in u)for u in data.terms])

def rooted(scores):
    # Maximum root margin and greedy cycle repair on the selected lexical nodes.
    import numpy as np
    n=len(scores)
    if not n:return [],0
    root=int((scores[:,0]-scores[:,1:].max(1)).argmax())+1
    h=[0]+(scores[:,1:].argmax(1)+1).tolist()
    h[root]=0
    corrections=0
    while True:
        done={0,root};cycles=[]
        for i in range(1,n+1):
            path=[];v=i
            while v not in done and v not in path:
                path.append(v);v=h[v]
            if v in path:cycles.append(path[path.index(v):])
            done.update(path)
        if not cycles:break
        valid=[i for i in range(1,n+1)if i==root or h[i]==root]
        for cyc in cycles:
            _,d,k=min((float(scores[d-1,h[d]]-scores[d-1,k]),d,k)for d in cyc for k in valid)
            h[d]=k;corrections+=1
        assert corrections<=n
    return h[1:],corrections

def extract(dev,ix,base,result):
    # Only encoder can see source indices, lexical mask and positional logits.
    arcs,types,pos=result
    q=base[1][:,2]>0
    z=dev.rows[ix,:arcs.shape[1]]
    values=torch.cat((dev.codes[z][:,:,:32],dev.values[ix,:z.size(1)]),2)
    values=values*dev.safe[z][:,:,None]
    metas=[];packets=[]
    for j in range(len(z)):
        ids=dev.lex[z[j]].nonzero().flatten()
        columns=F.pad(ids+1,(1,0))
        numeric=arcs[j,ids][:,columns].numpy()
        parents,repairs=rooted(numeric)
        rel=types[j,ids].clone()
        rel[:,TYPES.index('root')]=-1e4
        rel[:,TYPES.index('punct')]=-1e4
        relations=rel.argmax(1).tolist()
        tags=pos[j,ids,1:].argmax(1).add(1).tolist()
        if parents:relations[parents.index(0)]=TYPES.index('root')
        vec=[v.numpy().tobytes()for v in values[j,ids]]
        packet=tree(parents,relations,tags,vec,bool(q[j]))if len(ids)else (bool(q[j]),None)
        # Only this separate audit stream retains positions. Never delivered to realization.
        metas.append(dict(ids=(ids+1).tolist(),heads=parents,types=relations,pos=tags,repairs=repairs))
        packets.append(packet)
    return packets,metas

def read(packets,proj,grammar):
    import numpy as np
    # Decode canonical, positionless graph values by the frozen V601 rule.
    keys=set()
    def visit(node):
        keys.add(node[2])
        for c in node[3]:visit(c)
    for _,node in packets:
        if node:visit(node)
    keys=sorted(keys)
    lookup={}
    for i in range(0,len(keys),256):
        block=keys[i:i+256]
        h=torch.from_numpy(np.frombuffer(b''.join(block),dtype=np.float32).copy().reshape(-1,64))
        val,k=(rep(h)@proj.weight.T).topk(2,1)
        assert val.isfinite().all()
        for a,b,r,word in zip(val[:,0].tolist(),val[:,1].tolist(),k[:,0].tolist(),block):
            lookup[word]=proj.words[r] if a>.975 and a-b>1e-5 else '?'
    def convert(node):
        return (node[0],node[1],lookup[node[2]],tuple(sorted(convert(c)for c in node[3])))
    text=[]
    for q,node in packets:
        graph=convert(node)if node else None
        out=grammar.realize((q,graph))if graph else []
        text.append(dict(question=q,graph=graph,words=out,phrase=' '.join(out).replace(" n't","n't").replace(" '","'")))
    return text

def segment(x):
    # Document control only. Test sentence-final punctuation, not given spans.
    import re
    return re.split(r'(?<=[.!?])\s+(?=[A-Z])',x)
