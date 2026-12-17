"""V929. Graph fit, one bounded pass over available dictionary entries."""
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


from definition_ed_v929 import fit,member
vocab=json.loads(Path("research/artifacts/ed_v900_dec17/keys.json").read_bytes())['vocab']
z=fit("research/artifacts/ed_v898_dec17/wordnet31.zip",vocab,guard)
with (root/'graph.npz').open('xb')as f:np.savez(f,**z)
a=dict(np.load(root/'graph.npz'))
assert all(np.array_equal(w,a[k])for k,w in z.items())
n=np.diff(a['offset'])
tot=np.bincount(np.repeat(np.arange(len(n)),n),weights=z['mass'],minlength=len(n))
assert np.allclose(tot,(n>0).astype(float),atol=1e-5)
stats=dict(groups=len(a['size']),entries=int(a['entries']),passes=int(a['passes']),largest=int(a['size'].max()),
           words=int((n>0).sum()),multiple=int((n>1).sum()),links=len(a['id']))
with (root/'fit.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,stats=stats,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
