"""V913. Extract the neural response before any tree is fitted, without reading sense labels at test."""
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
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==640 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
from semantic_sets_v908 import Memberships
r=Memberships('research/artifacts/ed_v908_dec17/membership.pt','ca657a12893f6fce5edc6191e662507a1d4b0dce246a3f81b244162905ad9d03')
a=np.load('research/artifacts/ed_v900_dec17/split.npz')
x=a['ids'];o=a['offsets'];y=a['labels']
assert len(o)==38839 and o[30894]==len(y)
cache={}
def tap(k):
    def hook(mod,args,out):cache[k]=out
    return hook
r.model.shared[2].register_forward_hook(tap('kc'))
r.model.reduce.register_forward_hook(tap('kp'))
calls=0
for l,b,name in [(0,30894,'fit'),(30894,38838,'unlabeled')]:
    positions=np.flatnonzero(y>=0)if l==0 else np.arange(o[l],o[b])
    assert (l==0 and len(positions)==138019)or(l>0 and len(positions)==177907)
    feats=np.zeros((len(positions),264),np.float16)
    for j in range(l,b,64):
        guard()
        rows=range(j,min(b,j+64))
        seq=torch.nn.utils.rnn.pad_sequence([torch.tensor(x[o[i]:o[i+1]],dtype=torch.long)for i in rows],batch_first=True)
        mask=seq>0
        def get():
            global calls
            calls+=1;assert calls<=640
            _,p,_=r.read(seq,mask)
            return torch.cat([cache['kp'],cache['kc'],p.sqrt()],-1)[mask]
        v=get()
        if j==l:assert torch.equal(v,get())
        assert len(v)==o[rows.stop]-o[j]
        lo,hi=np.searchsorted(positions,[o[j],o[rows.stop]])
        feats[lo:hi]=v.numpy()[positions[lo:hi]-o[j]]
    assert np.isfinite(feats).all()
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,features=feats,positions=positions)
    del feats
assert calls==610
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
