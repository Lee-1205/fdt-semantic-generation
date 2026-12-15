"""Raw English -> fuzzy words -> contextual role queries. Never query the dev annotations."""
from text_ed_v598 import split,norm
import torch,re
from torch import nn
from torch.nn import functional as F
import math
def form(w):
    # Only for frozen features. Unrepresentable characters deliberately collapse.
    return re.sub('[^a-pr-y,.]','x',norm(w)).replace('q','x')[:16]
def shapes(w):
    return [w.istitle(),w.isupper(),w.isdigit(),not w.isalnum(),w.isalpha(),len(w)/16]
@torch.no_grad()
def lexicon(terms,net,prior,charge):
    bank=net[2]
    xyz=[];ids=[];gates=[]
    abc={c:i+1 for i,c in enumerate(prior['alphabet'])}
    for start in range(0,len(terms),256):
        charge('reader')
        batch=terms[start:start+256]
        raw=[form(w) for w in batch]
        x=torch.tensor([[abc[c]for c in s]+[0]*(16-len(s))for s in raw])
        e=net[0]
        h=e.form((e.ch(prior['table'])[x]*x.ne(0).unsqueeze(-1)).flatten(1))
        u=F.pad(h,(128,0))
        charge('probe')
        a,k=(8*F.normalize(bank.query(u),dim=1)@F.normalize(bank.anchor,dim=1).T).topk(8,1)
        mu=(a-2).sigmoid();p=mu/mu.sum(1,keepdim=True)
        kp=F.normalize((p.unsqueeze(-1)*bank.prior[k]).sum(1),dim=1)
        val=bank.value(u)*((mu/(1+mu))*p).sum(1,keepdim=True)
        xyz.append(torch.cat([kp,val],1))
        ids.append(k);gates.append(mu)
    return torch.cat(xyz),torch.cat(ids),torch.cat(gates)
def index(texts):
    ids={};order=[]
    for x in texts:order.append([ids.setdefault(t,len(ids)+1)for t in split(x)])
    return list(ids),order
class Web(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift=nn.Sequential(nn.Linear(110,80),nn.LayerNorm(80),nn.GELU())
        self.local=nn.ModuleList([nn.Conv1d(80,80,3,padding=i,dilation=i)for i in (1,1,2,4)])
        self.pre=nn.ModuleList([nn.LayerNorm(80)for _ in self.local])
        self.enc=nn.TransformerEncoderLayer(80,4,144,.12,activation='gelu',batch_first=True,norm_first=True)
        self.query=nn.Sequential(nn.LayerNorm(80),nn.Linear(80,6))
        self.null=nn.Linear(80,6)
        self.bits=nn.Linear(80,3)
        self.pos=nn.Linear(80,18+24)
    def forward(self,x,mask):
        z=self.lift(x)
        def masked(h):return h*mask[:,:,None]
        for norm,layer in zip(self.pre,self.local):
            u=layer(masked(norm(z)).transpose(1,2)).transpose(1,2)
            z=z+F.dropout(F.gelu(u),.14,self.training)
        z=self.enc(masked(z),src_key_padding_mask=~mask)
        logits=self.query(z).masked_fill(~mask[:,:,None],-1e4)
        h=(logits[:,:,0].softmax(1)[:,None]@z).squeeze(1)
        ptr=torch.cat([self.null(h)[:,None],logits],1)
        return ptr,self.bits(h),self.pos(z)
def objective(model,x,mask,y,bits,tags):
    ptr,aux,pos=model(x,mask)
    loss=F.cross_entropy(ptr,y,reduction='none')
    mult=torch.where(y>0,1.,torch.tensor([1.,.6,.45,.18,.45,.15]))
    total=(loss*mult).sum()/mult.sum()+.25*F.binary_cross_entropy_with_logits(aux,bits)
    for j,t in enumerate(pos.split([18,24],-1)):
        total=total+.36*F.cross_entropy(t.transpose(1,2),tags[:,:,j],ignore_index=0)
    return total, (ptr.argmax(1)==y).all(1).sum()
class Inputs:
    def __init__(self,texts,net,prior,charge):
        self.terms,rows=index(texts)
        codes,k,mu=lexicon(self.terms,net,prior,charge)
        assert torch.isfinite(codes).all()
        self.count=torch.bincount(k.flatten(),minlength=1024)
        # Use actual context writes, scoped independently to each sentence.
        self.codes=F.pad(codes,(0,0,1,0))
        self.shape=torch.tensor([[0.]*6]+[shapes(t)for t in self.terms])
        self.rows=nn.utils.rnn.pad_sequence([torch.tensor(r)for r in rows],batch_first=True)
        self.values=[]
        for i in range(0,len(texts),64):
            charge('control')
            indices=self.rows[i:i+64];z=indices-1;mask=indices.ne(0)
            a=k[z[mask]]+mask.nonzero()[:,0,None]*1024
            gate=mu[z[mask]]
            part=F.pad(codes[z[mask],32:],(0,1),value=1.)
            mem=part.new_zeros(len(indices)*1024,33)
            mem.index_add_(0,a.flatten(),(part[:,None,:]*gate[:,:,None]).reshape(-1,33))
            cell=mem[a]
            value=(gate[:,:,None]*cell[:,:,:32]/cell[:,:,32:].clamp_min(1e-7)).sum(1)/gate.sum(1,keepdim=True)
            bag=torch.zeros(*mask.shape,32)
            bag[mask]=value
            self.values.append(bag)
        self.values=torch.cat(self.values)
    def get(self,ix,arm='full'):
        z=self.rows[ix];n=int(z.ne(0).sum(1).max());z=z[:,:n]
        kp=self.codes[z,:32];kc=self.values[ix,:n]
        if arm=='prior_off':kp=kp*0
        if arm=='context_off':kc=kc*0
        usage=self.usage[ self.profiles[ix,None],z ]
        if arm=='usage_off':usage=usage*0
        return torch.cat([kp,kc,self.shape[z],usage],2),z.ne(0)

class Usage:
    """Train-only profiles by normalized form and two suffixes. Omit a full fold per training row."""
    def __init__(self,train,guard):
        from collections import defaultdict,Counter
        self.tables=[defaultdict(Counter)for _ in range(8)]
        for i,item in enumerate(train):
            if not i%256:guard()
            for t,(a,b,_)in zip(split(item['x']),item['tag'],strict=True):
                if a and b:
                    for k in self.keys(t):
                        hist=self.tables[i%8][k];hist[a-1]+=1;hist[16+b]+=1
    @staticmethod
    def keys(t):
        x=norm(t)
        return [(0,''),(2,x[-2:]),(3,x[-3:]),(4,x)]
    def prepare(self,source,training,guard):
        import numpy as np
        n=8 if training else 1
        output=np.zeros((n,len(source.terms)+1,40),dtype=np.float32)
        cache={}
        for i,t in enumerate(source.terms,1):
            if i%256==1:guard()
            u=np.zeros((n,40))
            for key,kappa in zip(self.keys(t),(0,20,12,2)):
                if key not in cache:
                    a=np.zeros((8,40),dtype=np.int32)
                    for j,d in enumerate(self.tables):
                        for col,c in d.get(key,{}).items():a[j,col]=c
                    count=a.sum(0,keepdims=True)
                    if training:count=count-a
                    cache[key]=(count,count[:,:17].sum(1,keepdims=True))
                count,total=cache[key]
                u=(count+kappa*u)/(total+kappa)
            output[:,i]=np.sqrt(u)
        source.usage=torch.from_numpy(output)
        source.profiles=torch.arange(len(source.rows))%n
        assert torch.isfinite(source.usage).all()
