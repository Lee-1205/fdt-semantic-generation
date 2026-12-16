"""Label-free forward pass for mixed-register dependency training."""
import torch
from torch.nn import functional as F
from web_ed_v604 import Inputs,features
def inputs_unassisted(sentences,net,prior,charge):
    u=Inputs(sentences,net,prior,charge)
    features(u)
    u.usage=torch.zeros(1,len(u.terms)+1,40)
    u.profiles=torch.zeros(len(sentences),dtype=torch.long)
    return u
def advance_input(groups,ix,sizes):
    seq=[];masks=[]
    start=0
    for z,indices,span in zip(groups,ix.split([64,48,12]),sizes,strict=True):
        assert ((indices>=start)&(indices<start+span)).all()
        x,mask=z.get(indices-start)
        seq.append(x);masks.append(mask);start+=span
    length=max(t.shape[1]for t in seq)
    x=torch.cat([F.pad(t,(0,0,0,length-t.size(1)))for t in seq])
    v=torch.cat([F.pad(t,(0,length-t.size(1)))for t in masks])
    assert x.shape==(124,length,110) and not x[:,:,70:].count_nonzero()
    return x,v
def free_heads(route,x,mask,features):
    code=route.encode(x,mask,features)
    choices=code[0].argmax(2)
    return (*route.read(code,choices),choices)
