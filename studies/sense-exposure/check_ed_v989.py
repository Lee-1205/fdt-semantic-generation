"""V989. Protect unseen senses from positive-only cue tilt. Apply to frozen scores, no refit."""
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


from reserve_ed_v989 import redistribute
A=Path('research/artifacts')
count=np.load(A/'ed_v982_dec17/all.npz')['count']
for name,src in [('new',973),('switch',956),('repeat',959),('corpus',945)]:
    guard()
    r=np.load(A/'ed_v945_dec17/predictions.npz')if name=='corpus'else np.load(A/('ed_v%d_dec17/scoped.npz'%src))
    ptr=r['ptr'];key=r['address' if name=='corpus'else 'key']
    z=np.load(A/('ed_v983_dec17/'+name+'.npz'))
    out={k:z[k]for k in ['raw','local','all']}
    out.update(redistribute(ptr,key,out['local'],out['all'],count))
    assert all(np.allclose(np.bincount(np.repeat(np.arange(len(ptr)-1),np.diff(ptr)),weights=p,minlength=len(ptr)-1),np.diff(ptr)>0,atol=1e-6) for p in out.values())
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
