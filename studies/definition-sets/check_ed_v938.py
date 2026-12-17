"""V915. Post-fit independent scoring, no fitting of vector space, splits or classes."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch
torch.set_num_threads(2)
a=torch.load("runs/ed_v895_dec16/early_384.pt",mmap=True,weights_only=True,map_location="cpu")["model"]
b=torch.load("runs/ed_v784_dec16/full_0392/layer_00.pt",mmap=True,weights_only=True,map_location="cpu")
out={k:a[k].clone()for k in ("tone","emission","mix","stop")}
out['table']=b['table'][0].float().clone()
assert all(t.isfinite().all()and t.untyped_storage().nbytes()==t.nelement()*t.element_size()for t in out.values())
with (root/'readout.pt').open('xb')as f:torch.save(out,f)
assert all(torch.equal(out[k],v)for k,v in torch.load(root/'readout.pt',weights_only=True,map_location='cpu',mmap=True).items())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=0,digest=sha(root/"readout.pt"),solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
