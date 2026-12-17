"""Compile numeric keys and project fuzzy packets. No intermediate token ID readout."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==400 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch
from torch.nn import functional as F
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
def get(f):return torch.load(f,weights_only=True,mmap=True,map_location='cpu')
b=get('research/artifacts/ed_v930_dec17/bridge.pt')
syn=get('research/artifacts/ed_v931_dec17/syntax.pt')
assert b['gap']==syn['gap']==2
raw=get('runs/ed_v784_dec16/full_0392/layer_00.pt')
# Compile only content/syntax feature kernels, discard addresses and vocabulary.
# The two group outputs are contractions of the full 8023-dimensional distribution.
stop=torch.zeros(199998);stop[[0,13,30]]=1
roles=b['cues'].transpose(0,1).flatten(1)
coeff=torch.cat([stop[:,None],syn['link'][:,None],roles,*b['affinity']],1)
active=coeff.abs().sum(1)>0
assert coeff.shape==(199998,22)
kernel=dict(keys=F.normalize(raw['table'][0].float()[active],dim=-1),values=coeff[active],relative=b['relative'])
with (root/'kernel.pt').open('xb')as f:torch.save(kernel,f)
del kernel,roles,stop,syn,b,coeff,active
w=get(root/'kernel.pt')
def dec(k):return raw['decode.'+k][0].float()
def lin(x,k):return F.linear(x,dec(k+'.weight'),dec(k+'.bias'))
calls=0
def project(packet):
    global calls
    guard();calls+=2;assert calls<=400
    z=F.normalize(lin(F.gelu(lin(F.layer_norm(packet,(384,),dec('0.weight'),dec('0.bias')),'1')),'3'),dim=1)
    # Numeric RBFs; the width is fixed using training packet scales.
    mass=torch.sigmoid(70*((z@w['keys'].T)-.50))
    feat=mass@w['values']/mass.sum(1,keepdim=True).clamp_min(1.)
    return z,feat
h=[];offset=[0];parts=[]
for fn,skip in [('runs/ed_v894_dec16/features.npz',1536),('runs/ed_v911_dec17/features.npz',0)]:
    with np.load(fn)as q:
        pos=q['offsets'][skip:]
        v=torch.from_numpy(q['packet'][pos[0]:])
        offset.extend((pos[1:]-pos[0]+offset[-1]).tolist())
        h.append(v)
        for j,packet in enumerate(v.split(1024)):
            z,r=project(packet)
            if j==0:assert all(torch.equal(i,k)for i,k in zip((z,r),project(packet)))
            parts.append((z,r))
assert len(offset)==1793 and offset[-1]==sum(len(t) for t in h)
state=dict(h=torch.cat(h),offset=torch.tensor(offset),code=torch.cat([i for i,j in parts]),response=torch.cat([j for i,j in parts]),relative=w['relative'])
assert all(y.isfinite().all() for y in state.values())
with (root/'packets.pt').open('xb')as f:torch.save(state,f)
assert all(torch.equal(t,get(root/'packets.pt')[k])for k,t in state.items())
assert all(sha(k)==v for k,v in plan['files'].items())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,sites=offset[-1],keys=len(w['keys']),solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
