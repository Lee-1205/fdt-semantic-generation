"""V858. Paired contextual readout. Every position, no label or target alignment in memory builder."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
a=p.parse_args()
root=Path(a.output)
plan=json.loads(Path(a.plan).read_bytes())
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==52
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from model_ed_v821 import Sense,unit
read=lambda f:json.loads(Path(f).read_bytes())
torch.manual_seed(858)
model=torch.load(plan['parent'],weights_only=True,map_location='cpu')['model']
net=Sense(model['K'],model['V'],'balanced')
net.load_state_dict(model,strict=True)
net.requires_grad_(False).eval()
base=torch.load(plan['base'],weights_only=True,map_location='cpu',mmap=True)['table'][0]
assert base.shape==(199998,128)
guard()
calls=0
def encode(x,mask):
    global calls
    guard()
    calls+=1
    assert calls<=52
    q,kp,kc,ix,mass,lex,ctx=net.encode(x,mask)
    # Denom per sentence. Counterfactual at each target: remove its own write only.
    # Use an explicit pairwise kernel to avoid subtracting nearly equal fp32 values.
    rho=torch.zeros((*q.shape[:2],1024)).scatter_(2,ix,mass)
    totals=rho.sum(1)
    affinity=(rho/totals[:,None,:].clamp_min(1e-6))@rho.transpose(1,2)
    assert torch.allclose(unit(affinity@q)[mask],kc[mask],atol=1e-5)
    own=affinity.diagonal(dim1=1,dim2=2).clone()
    assert torch.allclose(affinity.sum(-1)[mask],torch.ones_like(own[mask]),atol=2e-5)
    other=(totals[:,None,:]-rho).clamp_min(0)
    # Aggregate q from positions j != i assigned to each of i's eight keys.
    # Absent keys cannot contribute, even when the last bit of the sum differs.
    count=(rho>0).sum(1)
    accept=(count[:,None,:]>1)&(other>1.e-6)
    edge=((rho/other.clamp_min(1e-6))*accept)@rho.transpose(1,2)
    edge.diagonal(dim1=1,dim2=2).zero_()
    peer=unit(edge@q)
    support=edge.sum(-1)
    # Primary and contextual reads are persisted without any raw hidden-state channel.
    # Ref is for logit agreement and Kc ablations. No selected positions here.
    return dict(kp=kp,kc=kc,peer=peer,own=own[...,None],support=support[...,None],
                ref=net.decode(kp+kc),ix=ix,mass=mass)
def build(inputs,features,n,nt,batch):
    seq=read(inputs)[:n]
    f=np.load(features,allow_pickle=False)
    hh=torch.from_numpy(f['h'][:nt])
    lens=list(map(len,seq))
    off=np.cumsum([0]+lens)
    assert nt==sum(lens) and len(seq)==n and max(lens)<=105 and np.array_equal(f['offsets'][:n+1],off)
    assert hh.shape==(nt,1536)and hh.isfinite().all()
    order=sorted(range(n),key=lens.__getitem__)
    flat=torch.tensor([t for row in seq for t in row])
    store={}
    mark=np.zeros(nt,dtype='int8')
    repeats=0
    for i in range(0,n,batch):
        guard()
        group=order[i:i+batch]
        width=lens[group[-1]]
        mask=torch.arange(width)[None,:]<torch.tensor(lens)[group,None]
        j=torch.tensor(off[group])[:,None]+torch.arange(width)[None,:]
        j=j.masked_fill(~mask,0)
        x=torch.cat([hh[j],base[flat[j]].half()],-1)
        y=encode(x,mask)
        if not i:
            check=encode(x,mask)
            assert all(torch.equal(y[k],check[k])for k in y)
            repeats+=1
        dst=j[mask].numpy()
        mark[dst]+=1
        for k,z in y.items():
            u=z[mask].numpy()
            assert np.isfinite(u).all()
            if k not in store:store[k]=np.empty((nt,u.shape[-1]),np.int16 if k=='ix' else np.float32)
            store[k][dst]=u
    assert repeats==1 and (mark==1).all()
    return dict(**store,offsets=off)
# 3048/80 -> 39 batches + 1 replay. 128/16 -> 8 batches + 1 replay.
out=build(plan['input'],plan['features'],3048,51094,80)
guard()
paired=build(plan['double'],plan['second'],128,6664,16)
assert calls==49
assert all(torch.equal(t,model[k])for k,t in net.state_dict().items())
guard()
assert not torch.cuda.is_initialized()
hashes={}
for name,o in [('normal',out),('paired',paired)]:
    f=root/(name+'.npz')
    with f.open('xb')as fd:np.savez(fd,**o)
    hashes[name]=sha(f)
assert sum(f.stat().st_size for f in root.glob('*.npz'))<160*2**20
assert all(sha(f)==v for f,v in plan['files'].items())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,updates=0,outputs=hashes)))
print('CPU_PREFLIGHT_PASS')
