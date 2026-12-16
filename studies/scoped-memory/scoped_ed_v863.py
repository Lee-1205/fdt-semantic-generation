"""V863. Apply sentence-scoped Kc at the V784 write, compare a fuzzy eligibility gate. No raw token channel to D."""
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
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==240
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from collections import Counter
read=lambda f:json.loads(Path(f).read_bytes())
calls=Counter()
def debit(op):
    guard()
    calls[op]+=1
    assert sum(calls.values())<=240
saved=torch.load(plan['base'],map_location='cpu',weights_only=True,mmap=True)
net={n:p[0]for n,p in saved.items()if n.startswith(('decode.','bind.','context.','prior','table'))}
assert net['table'].shape==(199998,128)
def linear(x,k):return F.linear(x,net[k+'.weight'],net[k+'.bias'])
def decode(mem):
    debit('decode')
    a=F.layer_norm(mem,(384,),net['decode.0.weight'],net['decode.0.bias'])
    return F.normalize(linear(F.gelu(linear(a,'decode.1')),'decode.3'),dim=-1)
table=net['table'].float()
def emit(y):
    # Frozen vocabulary. Emulate the bfloat16 score rounding with fp32 CPU accumulation.
    ans=[]
    for t in y.split(96):
        debit('vocabulary')
        v=(t.bfloat16().float()@table.T).bfloat16()
        assert v.isfinite().all()
        ans.append(v.float().argmax(1))
        del v
    return torch.cat(ans)
def pack(x):
    k=F.normalize(x[:,:128],dim=1)
    c=F.normalize(x[:,128:],dim=1)
    return torch.cat([k,c],1)
# Supervised only on A. Includes the 48 uses of hold that must not be rewritten.
old=np.load(plan['features']);var=np.load(plan['extra'])
tags=read(plan['train'])+read(plan['new_train'])
tr=torch.from_numpy(np.concatenate([old['packet'][:old['offsets'][192]],var['packet'][:var['offsets'][576]]]))
off=np.concatenate([old['offsets'][:193],var['offsets'][1:577]+old['offsets'][192]])
assert len(tags)==768 and off[-1]==len(tr)==7572
label=torch.zeros(len(tr),dtype=torch.float64)
for i,row in enumerate(tags):
    if row[5] in (0,1):
        assert 0<=row[0]<off[i+1]-off[i]
        label[off[i]+row[0]]=1
assert label.sum()==480
Z=pack(tr).double()
# Fixed squared loss and midpoint threshold. No thresholds selected from DEV.
M=Z.T@Z+torch.eye(Z.size(1),dtype=Z.dtype)
rhs=Z.T@label
coef=torch.linalg.solve(M,rhs)
assert (M@coef-rhs).abs().max()<1e-9
with (root/'eligibility.pt').open('xb')as file:torch.save(dict(coef=coef,threshold=.5,ridge=1.),file)
state=torch.load(root/'eligibility.pt',weights_only=True,map_location='cpu')
assert torch.equal(coef,state['coef'])
def eligibility(x):return pack(x).double()@state['coef']
def build(ff,spans):
    debit('write')
    h,ix,mass=ff
    n=len(h)
    rho=torch.zeros((n,1024)).scatter_(1,ix,mass)
    assert torch.allclose(rho.sum(1),torch.ones(n),atol=1e-5)
    value=torch.cat([linear(h,'bind')[:,128:],linear(h,'context')],1)
    key=rho@net['prior']
    ctx=torch.empty_like(value)
    assert spans[0]==0 and spans[-1]==n and (np.diff(spans)>0).all()
    for l,r in zip(spans,spans[1:]):
        a=rho[l:r]
        # Equivalent support-only slot computation. No information crosses a boundary in this read.
        cols=a.sum(0)>0
        a=a[:,cols]
        slot=a.T@value[l:r]/a.sum(0).clamp_min(1e-6)[:,None]
        ctx[l:r]=a@slot
    return torch.cat([key,ctx],1)
guard()
ff=np.load(plan['fresh']);i=ff['offsets'][512]
assert i==3840 and len(ff['h'])-i==8400
features=[torch.from_numpy(ff[k][i:]).to(dtype)for k,dtype in [('h',torch.float32),('ix',torch.long),('wt',torch.float32)]]
off=ff['offsets'][512:]-i
# Punctuation masks are formed on input only, with no predicted lengths or span labels.
words=read(plan['readings'])[512:]
assert np.array_equal(off,np.cumsum([0]+list(map(len,words))))
bounds=np.unique(np.r_[off,np.flatnonzero(np.isin(np.concatenate(words),[13,30,0]))+1])
del words
full=build(features,off)
split=build(features,bounds)
assert torch.equal(split[:,:128],full[:,:128])
assert torch.equal(build(features,bounds),split)
base=torch.from_numpy(ff['packet'][i:])
dcode=torch.from_numpy(ff['dcode'][i:])
old_ids=torch.from_numpy(np.load('runs/ed_v852_dec16/base.npy')[-8400:]).long()
y=decode(full);orig=decode(base);new=decode(split)
device_shift=float((F.normalize(y,dim=1)*dcode).sum(1).min())
assert device_shift>.999
# Reconstruct the matched fp16-cache control and the intervention on identical h.
out_full=emit(y);out_split=emit(new)
assert torch.isfinite(new).all()
scores={k:eligibility(v).numpy() for k,v in [('full',full),('split',split),('old',base)]}
modes=dict(full=out_full.numpy(),split=out_split.numpy(),old=old_ids.numpy())
flags={k:v>.5 for k,v in scores.items()}
# Previous V862 scores are generated before this code, independently of the evaluation key.
prev=np.load('research/artifacts/ed_v862_dec16/edits.npz')
assert np.array_equal(off,prev['offsets'])
result=dict(offsets=off,bounds=bounds,**{'score_'+k:v for k,v in scores.items()})
for k,x in modes.items():
    result[k]=x
    for level in ['normal','kc','both']:
        original=prev[level+'_gate']>0
        for limit in [False,True]:
            accept=(original&flags[k])if limit else original
            result[k+'_'+level+('_gate'if limit else '')]=np.where(accept,prev[level+'_pred'],x)
with (root/'pred.npz').open('xb')as file:np.savez(file,**result)
assert all(sha(f)==v for f,v in plan['files'].items())
guard()
assert not torch.cuda.is_initialized()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=dict(calls),updates=0,solves=1,threshold=.5,segments=len(bounds)-1,control_diff=int((out_full!=old_ids).sum()),min_cos=device_shift,decode_max_gap=float((orig-dcode).abs().max()),pred=sha(root/'pred.npz'),gate=sha(root/'eligibility.pt'))))
print('CPU_PREFLIGHT_PASS')
