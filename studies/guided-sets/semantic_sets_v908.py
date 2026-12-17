"""V908. Standalone CPU reader. Offline export once, then a single weights-only asset.
Input list contains decoded word forms from a frozen codec OR direct English for a separate demo.
"""
from pathlib import Path
import re,math,json,hashlib,os
import torch
import numpy as np
from model_ed_v901 import Sets,compile_prior
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def terms(text):
    return re.findall(r'[a-z]+|[0-9]+|[^a-z0-9\s]',text.lower().replace('_',' '))

class Memberships:
    def __init__(self,path,expected):
        if digest(path)!=expected:raise ValueError('asset pin')
        r=torch.load(path,map_location='cpu',weights_only=True)
        self.vocab={s:i for i,s in enumerate(r['vocab'])}
        self.model=Sets(r['ntrain'],'seed')
        self.model.load_state_dict(r['model'],strict=True)
        self.model.requires_grad_(False).eval()
        self.labels=r['classes'];self.names=r['names']
        self.bank=r['bank']
        self.logprior=r['logprior']
        self.lookup=r['lookup']
        self.coeff=r['coeff']
        self.ix=r['ix'];self.wt=r['wt'];self.detail=r['detail']
    @torch.inference_mode()
    def infer(self,words):
        if not 0<len(words)<=100:raise ValueError('expected 1..100 units in this experiment')
        x=torch.tensor([[self.vocab.get(w,1)for w in words]])
        return self.read(x,torch.ones_like(x,dtype=torch.bool))
    @torch.inference_mode()
    def read(self,x,mask):
        full,lex,*_=self.model(x,mask,self.bank)
        pre=self.logprior[x]
        score=pre+self.coeff*(full-lex)
        return pre.softmax(-1),score.softmax(-1),full.softmax(-1)
    def trace(self,text):
        w=terms(text);base,post,raw=self.infer(w)
        out=[]
        def top(u):return [(self.labels[int(k)],round(float(u[k]),4))for k in u.argsort(descending=True)[:3]]
        for j,key in enumerate(w):
            v=self.vocab.get(key,1)
            items=[];coverage=0.
            detail=torch.zeros(512)
            for c,idx in self.lookup.get(v,()):
                mass=float(post[0,j,c])
                detail+=mass*self.detail[idx]
                coverage+=mass
                for k,b in zip(self.ix[idx],self.wt[idx]):
                    if float(b)>0:items.append((40+int(k),mass*float(b)))
            groups=sorted(items,key=lambda kv:-kv[1])[:4]
            out.append(dict(word=key,missing=v==1,base=top(base[0,j]),context=top(post[0,j]),neural=top(raw[0,j]),
                induced=[(k,round(b,5))for k,b in groups],coverage=round(coverage,5),
                detail_norm=round(float((detail[:256]-detail[256:]).norm()),5)))
        return out

def export(folder):
    # No scoring files, evaluation decisions or text are needed by the exported model.
    from collections import defaultdict
    N=Path('research/artifacts/ed_v900_dec17')
    J=Path('research/artifacts/ed_v904_dec17')
    D=Path('runs/ed_v901_dec17')
    files=[N/'keys.json',N/'split.npz',J/'context.npz',D/'seed_2308.pt']
    pins=['92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad','407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23','31ab9eabac64f9064d5e826254aa2ef639e5c87e3b0708ed873940762105e77d','57bf688604a374eab313ac3f6faba76c9bda5286450e0fc4b644384a481062a1']
    assert list(map(digest,files))==pins
    keys=json.loads(files[0].read_bytes())
    keys.pop('documents')
    a=np.load(files[1])
    ix,wt,par=[torch.from_numpy(a[k])for k in ['ix','weight','parent']]
    ix,par=ix.long(),par.long()
    prior=compile_prior(ix,wt,par)
    lab=a['labels'];ids=a['ids'][:len(lab)];ok=lab>=0
    count=np.zeros_like(prior.numpy())
    np.add.at(count,(ids[ok],lab[ok]),np.where(np.flatnonzero(ok)>=a['offsets'][28888],4,1))
    rate=count.sum(0)/count.sum()
    f=count+prior.numpy()+.2*rate
    logprior=torch.from_numpy(np.log(f/f.sum(1,keepdims=True)))
    u=np.load(files[2])
    assert np.array_equal(u['types'],np.unique(ids))
    addr=torch.zeros(len(prior),dtype=torch.long)
    addr[torch.from_numpy(u['types']).long()]=torch.arange(1,len(u['types'])+1)
    lookup=defaultdict(list)
    for i,(word,tag)in enumerate(zip(u['types'][u['form']],u['meaning'])):
        lookup[int(word)].append((int(tag),i))
    v=torch.from_numpy(u['train_feat'])
    h=torch.cat([v.relu(),(-v).relu()],-1)
    assert torch.equal(h[:,:256]-h[:,256:],v)
    item=dict(model=torch.load(files[3],map_location='cpu',weights_only=True)['model'],
        ntrain=len(u['types']),bank=(addr,prior,ix,wt,par),lookup=dict(lookup),coeff=.25,
        ix=torch.from_numpy(u['train_ix']),wt=torch.from_numpy(u['train_wt']),detail=h,
        logprior=logprior,pins=pins,**keys)
    assert torch.isfinite(logprior).all()
    path=folder/'membership.pt'
    with path.open('xb')as g:torch.save(item,g);g.flush();os.fsync(g.fileno())
    return path,digest(path)
