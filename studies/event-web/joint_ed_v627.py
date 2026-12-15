"""V627. Read a relation conditional on its resolved parent. All tensors on CPU."""
import torch,math
from torch import nn
from torch.nn import functional as F
from web_ed_v604 import rooted,objective
from graph_ed_v604 import TYPES

def flip_valid(x,mask):
    i=mask.sum(1)[:,None]-1-torch.arange(x.size(1))
    return x.gather(1,i.clamp_min(0)[:,:,None].expand_as(x))*mask[:,:,None]

def resolve(arc,lex):
    selected=torch.zeros_like(lex,dtype=torch.long)
    for j in range(len(arc)):
        ids=lex[j].nonzero().flatten()
        cols=F.pad(ids+1,(1,0))
        h,_=rooted(arc[j,ids][:,cols].numpy())
        if h:selected[j,ids]=cols[h]
    return selected

class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix=nn.Sequential(nn.Linear(238,160),nn.LayerNorm(160),nn.GELU())
        self.left=nn.ModuleList(nn.LSTM(160,80,batch_first=True) for _ in range(2))
        self.right=nn.ModuleList(nn.LSTM(160,80,batch_first=True) for _ in range(2))
        self.norm=nn.ModuleList(nn.LayerNorm(160)for _ in range(2))
        self.up=nn.Linear(160,97)
        self.down=nn.Linear(160,96)
        self.root=nn.Linear(160,1)
        self.offset=nn.Embedding(61,16)
        self.b=nn.Linear(160,16)
        self.pos=nn.Linear(160,18)
        self.parent=nn.Linear(160,80)
        self.child=nn.Linear(160,80)
        self.label=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.18),nn.Linear(128,len(TYPES)))

    def encode(self,x,mask,base):
        ptr,_,tag,z=base
        a,b=tag.split([18,24],-1)
        u=self.mix(torch.cat([x,z,a.softmax(2),b.softmax(2),ptr.softmax(1)[:,1:]],2))
        for l,r,norm in zip(self.left,self.right,self.norm):
            v=F.dropout(u,.20,self.training)
            ctx=torch.cat([l(v)[0],flip_valid(r(flip_valid(v,mask))[0],mask)],-1)
            u=norm(u+F.dropout(ctx,.20,self.training))*mask[:,:,None]
        v=F.dropout(u,.17,self.training)
        k=torch.arange(mask.size(1))
        delta=k[None,:]-k[:,None]
        offset=self.offset(30+delta.clamp(-30,30))
        key,bias=self.up(v).split([96,1],-1)
        arc=(self.down(v)@key.transpose(1,2))/math.sqrt(96)+bias.transpose(1,2)
        arc=arc+torch.einsum('bik,ijk->bij',self.b(v),offset)
        arc=arc.masked_fill(~mask[:,None,:]|delta.eq(0)[None],-1e4)
        arc=torch.cat([self.root(v)+.35*ptr[:,1:,0:1],arc],2)
        return arc,self.pos(u),self.child(v),self.parent(v),offset

    def read(self,code,indices):
        arc,pos,child,parent,offset=code
        if indices is None: # diagnostic only, same frozen weights
            p=arc.softmax(2)[:,:,1:]
            h=p@parent
            d=torch.einsum('bij,ijk->bik',p,offset)
        else:
            h=F.pad(parent,(0,0,1,0)).gather(1,indices[:,:,None].expand_as(parent))
            d=F.pad(offset,(0,0,1,0))[torch.arange(indices.size(1))[None],indices]
        return arc,self.label(torch.cat([child,h,child*h,d],2)),pos

    def supervise(self,x,mask,base,y):
        assert self.training
        out=self.read(self.encode(x,mask,base),y[:,:x.size(1),0].clamp_min(0))
        return objective(out,y)

    @torch.no_grad()
    def forward(self,x,mask,base,lex):
        assert not self.training and lex.dtype==torch.bool and not (lex&~mask).any()
        code=self.encode(x,mask,base)
        chosen=resolve(code[0],lex)
        main=self.read(code,chosen)
        return main,self.read(code,None)[1],chosen
