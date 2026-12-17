"""V933. Fill uncovered forms using a deterministic training-time prior."""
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


from morphology_ed_v933 import build
vocab=json.loads(Path("research/artifacts/ed_v900_dec17/keys.json").read_bytes())['vocab']
z=dict(np.load('research/artifacts/ed_v929_dec17/graph.npz'))
u=build(z,vocab,"research/artifacts/ed_v898_dec17/wordnet31.zip",guard)
with (root/'graph.npz').open('xb')as f:np.savez(f,**u)
a=dict(np.load(root/'graph.npz'));n=np.diff(z['offset']);h=np.diff(a['offset'])
assert all(np.array_equal(a[k],q)for k,q in u.items())
assert (n[n>0]==h[n>0]).all()
assert np.allclose(np.bincount(np.repeat(np.arange(len(h)),h),weights=a['mass'],minlength=len(h)),(h>0).astype(float),atol=1.e-5)
tr,fr=a['inherited'].T
assert np.all(n[tr]==0)and np.all(n[fr]>0)and set(tr)==set(np.flatnonzero((n==0)&(h>0)))
stats=dict(old=int((n>0).sum()),covered=int((h>0).sum()),derived=len(np.unique(tr)),multiple=int((np.bincount(tr)>1).sum()))
with (root/'stats.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,stats=stats,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
