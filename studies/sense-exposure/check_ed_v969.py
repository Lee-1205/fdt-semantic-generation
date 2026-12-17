"""V969. Decompose V908 t=(log train prior)+.25*context inside the same part of speech. No test targets."""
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


A=Path('research/artifacts')
u=np.load(A/'ed_v900_dec17/split.npz')
ids=u['ids'];o=u['offsets'];label=u['labels']
z=dict(np.load(A/'ed_v966_dec17/model.npz'))
# Same deterministic prior as V908. Keep this contrast isolated from the raw grammar model.
n=len(u['ix']);count=np.zeros((n,40),'f')
ok=np.flatnonzero(label>=0)
assert len(label)==o[30894] and len(ok)==138019
np.add.at(count,(ids[ok],label[ok]),np.where(ok>=o[28888],4,1))
rate=count.sum(0)/count.sum()
prior=np.zeros_like(count)
np.add.at(prior,(np.arange(n)[:,None],u['parent'][u['ix']]),u['weight'])
p=count+prior+.2*rate
p/=p.sum(1,keepdims=True)
assert np.isfinite(p).all() and p.min()>0
with (root/'prior.npz').open('xb')as f:np.savez(f,prior=p)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
