"""V908. Standalone CPU export and replay on all 7944 held rows, 63 batches plus a demo and replay."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==65 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from semantic_sets_v908 import export,Memberships,terms
for name in ['LICENSE','SemCor_README']:
    shutil.copyfile(Path('research/artifacts/ed_v900_dec17')/name,root/name)
asset,digest=export(root)
guard()
r=Memberships(asset,digest)
out=[]
z=np.load('research/artifacts/ed_v900_dec17/split.npz')
off=z['offsets'][30894:];ids=z['ids']
calls=0
for i in range(0,len(off)-1,128):
    guard()
    lens=np.diff(off)[i:i+128]
    m=np.arange(lens.max())[None,:];mask=m<lens[:,None]
    x=ids[np.where(mask,off[i:i+len(lens),None]+m,0)]*mask
    calls+=1
    with torch.inference_mode():b,p,raw=r.read(torch.tensor(x,dtype=torch.long),torch.tensor(mask))
    assert torch.allclose(p.sum(-1),torch.ones_like(p[...,0]))
    out.append(p.argmax(-1).numpy()[mask])
pred=np.concatenate(out)
assert len(pred)==177907
with (root/'replay.npy').open('xb')as f:np.save(f,pred)
sample='I see the lake. I see why the bridge was closed.'
a=r.trace(sample);b=r.trace(sample);calls+=2
assert a==b and calls==65 and len(a)==len(terms(sample))
with (root/'demo.json').open('x')as f:json.dump(a,f,indent=1)
guard()
assert all(sha(f)==v for f,v in plan['files'].items())
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,model=digest,replay=sha(root/'replay.npy'),asset=asset.stat().st_size)))
print('CPU_PREFLIGHT_PASS')
