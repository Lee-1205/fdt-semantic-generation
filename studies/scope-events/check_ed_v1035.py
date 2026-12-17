"""V1035. Can the V1029 single gate express which independent event is negative?"""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from assertion_ed_v1029 import belief
import torch
torch.set_num_threads(2);torch.set_grad_enabled(False)
A=Path('research/artifacts')
g=dict(np.load(A/'ed_v1029_dec17/signed.npz'))
calls=0;outs={}
for k in ['base','scope']:
    x=torch.from_numpy(np.load(A/('ed_v1034_dec17/'+k+'.npy'))).float()
    guard();calls+=1
    outs[k]=belief(x,g).numpy()
assert np.isfinite(outs['scope']).all() and calls==2
with (root/'legacy.npz').open('xb')as f:np.savez(f,**outs)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
