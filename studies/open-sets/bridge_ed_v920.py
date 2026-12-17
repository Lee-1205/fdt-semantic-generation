"""V920. Fit persistent concept affinities and local role cues, then discard annotations and lexicon.
Inference takes only hidden packets, their frozen neural readout and learned tables.
"""
import torch
import numpy as np
from collections import defaultdict,Counter
import zipfile
from torch.nn import functional as F

def fit_taxonomy(zfile,tokenizer,examples):
    # Shortest shared hypernym path across noun.attribute senses. No frequency rank.
    up={};nodes=defaultdict(set)
    with zipfile.ZipFile(zfile)as z:
        for line in z.open('wordnet31/data.noun'):
            if line.startswith(b' '):continue
            a=line.decode('latin1').split('|')[0].split()
            if a[1]!='07':continue
            r=4+2*int(a[3],16)
            for word in a[4:r:2]:nodes[word.lower()].add(a[0])
            up[a[0]]={a[j+1]for j in range(r+1,r+1+4*int(a[r]),4) if a[j]=='@'}
    def closure(s):
        stack=set(s);d={}
        for k in range(5):
            for v in stack:d[v]=k
            stack=set().union(*(up.get(v,())for v in stack))-d.keys()
        return d
    def form(w):return tokenizer.decode_single_token_bytes(w).decode('utf8','ignore').strip().lower()
    groups=[closure(set().union(*(nodes[form(w)]for w in e)))for e in examples]
    assert all(groups) and not examples[0]&examples[1]
    def kernel(k):
        u=closure(nodes[k])
        dist=[min([u[x]+g[x]for x in u.keys()&g.keys()]+[9]) for g in groups]
        return [2.**(-v)if v<=4 else 0. for v in dist]
    affinity={w:kernel(w)for w in list(nodes)}
    bank=torch.zeros(199998,2)
    for b,i in tokenizer._mergeable_ranks.items():
        try:key=b.decode().strip().lower()
        except UnicodeError:continue
        if key in affinity:bank[i]=torch.tensor(affinity[key])
    return bank

def fit(guide,train_readouts,tokenizer,zfile):
    assert len(guide)==len(train_readouts)==1536
    count=defaultdict(Counter);members=[set(),set()]
    for g,row in zip(guide,train_readouts):
        tag={}
        for loc,c in zip(g['positions'],g['first']):
            for i,p in enumerate(loc):tag[p]=i
            for j,p in enumerate(loc[5:]):members[j^c].add(int(row[p]))
        # Estimate conditional role frequency strictly inside the addressed event.
        stops=[-1]+[j for j,x in enumerate(row)if x in (13,30,0)]
        assert g['query']>stops[-2]
        for ev in g['positions']:
            lo=max(i for i in stops if i<ev[4])+1
            hi=min(i for i in stops if i>ev[4])
            for j in range(lo,hi):
                for side in [-1,1]:
                    if lo<=j+side<hi:count[side,int(row[j+side])][tag.get(j,7)]+=1
    # Additional unlexicalized cue over OTHER slots. Infer a relative rule only
    # if all TRAIN events agree. Backoff always re-addresses the selected event.
    relative=torch.zeros(7,4,33)
    for g in guide:
        for loc in g['positions']:
            for ref,r in enumerate(loc):
                for j,v in enumerate(loc[:4]):
                    if ref!=j and abs(v-r)<=16:relative[ref,j,16+v-r]+=1
    relative=relative/(2*len(guide))
    # Uniform reliability threshold, no manual lexical list or role-specific exception.
    cues=torch.zeros(2,199998,7)
    for (side,i),counts in count.items():
        k,n=counts.most_common(1)[0];total=sum(counts.values())
        if k<7 and n>=128 and n/total>=.98:cues[int(side>0),i,k]=n/(total+1)
    gap={v[6]-v[5]for g in guide for v in g["positions"]}
    assert len(gap)==1
    return dict(relative=relative,gap=gap.pop(),affinity=fit_taxonomy(zfile,tokenizer,members),cues=cues)

def route(state,codec,pred,valid,bank):
    # Anchor the event by the original model's soft object selection.
    N=valid.shape[1]; device=pred.device
    seg=((pred==13)|(pred==30)|(pred==0)).long().cumsum(-1)
    # Relative scope via the last complete statement (all TRAIN query sites).
    # Input-only soft pointer, with no comparison of token ids.
    last=seg.gather(1,(valid.sum(1)-2).clamp_min(0)[:,None])
    query=(seg==last)&valid
    scores=state['tag'].log_softmax(-1)
    def attend(k):
        return (4*scores[:,:,k]).masked_fill(~query,-1.e6).softmax(-1)
    q=F.normalize(attend(7)[:,None]@codec,dim=-1)
    sim=(codec*q).sum(-1)
    score=(36*sim+.5*scores[:,:,4].clamp_min(-8)).masked_fill(~((seg<last)&valid),-1.e6)
    key=score.softmax(-1)
    obj=key.argmax(1,keepdim=True)
    head=(attend(8)[:,None]@state['point'].softmax(-1)).squeeze(1)
    prob=(scores[:,:,9]-torch.logsumexp(scores[:,:,[0,1,2,3,4,5,6,7,8,10]],-1)).masked_fill(~query,-1.e6)
    neg=(torch.logsumexp(prob*1.5,dim=1)/1.5-1.5).sigmoid()
    pos=torch.arange(N,device=device)[None,:]
    core=(seg==seg.gather(1,obj))&valid&(pos!=obj)
    cues=bank['cues']
    prev=F.pad(cues[0,pred[:,:-1]],(0,0,1,0))
    nxt=F.pad(cues[1,pred[:,1:]],(0,0,0,1))
    cue=torch.maximum(prev,nxt).transpose(1,2)[:,:4]*core[:,None,:]
    # Only assign a role by local evidence if unique. Preserve the neural fallback.
    rel=(pos-obj).clamp(-16,16)+16
    cue=torch.maximum(cue,(bank['relative'][4].T[rel].transpose(1,2)==1).to(cue)*core[:,None,:])
    # Learn adjacent cues from surface context; infer remaining role probabilities
    # using the addressed object and the original prediction logits.
    bias=state['relative'][:4,((pos-obj).clamp(-24,24)+24)].transpose(0,1)
    bias=bias-.65*(pos-obj).abs().clamp_max(32).float()[:,None,:]
    a=(2.5*scores[:,:,:4].transpose(1,2)+bias).masked_fill(~core[:,None,:],-1.e5).softmax(-1)
    unique=(cue>0).sum(-1,keepdim=True)==1
    role=torch.where(unique,cue/cue.sum(-1,keepdim=True).clamp_min(1.e-8),a)
    slots=torch.cat([role@codec,key[:,None,:]@codec],1)
    # Contextual pair binding after the selected object, allowing a neighboring clause.
    sim=bank['affinity'][pred]
    support=sim.amax(-1)
    d=bank["gap"]
    left=support[:,:-d];right=support[:,d:]
    span=(pos[:,:-d]>obj)&(pos[:,d:]<=obj+24)&valid[:,d:]
    strength=(left*right).sqrt()*span
    near=torch.exp(-.24*(pos[:,:-d]-obj).clamp_min(0))
    route=strength*near
    weight=(route/route.amax(-1,keepdim=True).clamp_min(1.e-9)).pow(6)
    weight=weight/weight.sum(-1,keepdim=True).clamp_min(1.e-8)
    base=sim.pow(2);base=base/base.sum(-1,keepdim=True).clamp_min(1.e-8)
    pair=torch.stack([torch.einsum('bn,bnc->bc',weight,t)for t in (base[:,:-d],base[:,d:])],1)
    combined=(pair*head[:,:,None]).sum(1)
    active=route.amax(-1)>0
    sense=torch.where(active[:,None],combined,state['sense'])
    return slots,sense,unique.squeeze(-1),active,role.argmax(-1),weight.argmax(-1),neg,obj[:,0],attend(7).argmax(-1),head
