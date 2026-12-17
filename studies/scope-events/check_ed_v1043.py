"""V1043. Train-only fuzzy actor prototype and case canonicalization for quantities. No test inputs."""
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


A=Path("research/artifacts")
fit=np.load(A/'ed_v1034_dec17/fit.npy',mmap_mode='r')
tags=np.load(A/'ed_v1033_dec17/train.npz')['role']
signed=np.load(A/'ed_v1033_dec17/sign.npz')
assert fit.shape==(8192,32,516)
def stats(x,y):
    # Discard instances and context; keep type centers in the pretrained distributional space.
    # A pair of people have identical membership in the actor type, independent of direction.
    unit=x[:,:,:96].copy()
    bank={}
    for j in range(0,len(x),256):
        guard()
        for a,z,k in zip(unit[j:j+256].reshape(-1,96),x[j:j+256,:,-128:].reshape(-1,128),y[j:j+256].flatten()):
            if not a.any():continue
            key=a.tobytes()
            cl=1 if k in (2,3)else 2 if k==4 else 0
            if key in bank:assert bank[key][0]==cl
            else:bank[key]=(cl,z)
    keys=sorted(bank)
    centers=np.array([np.frombuffer(k,dtype='e')for k in keys],dtype='f')
    classes=np.array([bank[k][0]for k in keys])
    values=np.array([bank[k][1]for k in keys if bank[k][0]==2],dtype='f')
    assert np.isfinite(centers).all() and values.shape==(9,128)
    return dict(actors=centers[classes==1],other=centers[classes!=1],quantity=centers[classes==2],lower=values)
a=stats(fit,tags)
r=stats(fit[::-1],tags[::-1])
assert all(np.array_equal(a[k],r[k])for k in a)
assert len(a['actors'])==48
non=(signed['types']@signed['value'].T).max(1)
peak=non[non<.999].max()
assert (non>.999).sum()==6
a['threshold']=np.float32(peak+.25*(1.-peak))
a['scale']=np.float32(12/(a['threshold']-peak))
with (root/'centers.npz').open('xb')as f:np.savez(f,**a)
print(len(a['other']),float(a['threshold']),float(a['scale']))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
