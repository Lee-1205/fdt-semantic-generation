"""V1102. Fit three bounded CPU ridge probes (form, shared prior+form, prior+form+context). Frozen upstream; no neural updates. Three solves and one train feature pass plus repeat slice."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==3
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from read_ed_v1102 import embed,inputs,fit
batch=load(1100,'fit')
assert set(batch.files)=={'mark','p','pw','c','cw'}
z=dict(batch)
B=load(1096,'model')['D']
a=load(1101,'targets')
ix=a['at'];y=a['y']
n=int(y.max())+1
assert len(ix)==len(y)==48797 and n==1662
X=np.empty((len(y),393),'f')
for i in range(0,len(y),512):
    guard()
    k=slice(i,i+512);u=ix[k]
    X[k]=inputs(*embed(z,u,u,B))
assert np.array_equal(X[:512],inputs(*embed(z,ix[:512],ix[:512],B)))
pack=dict(bank=B,freq=np.bincount(y))
stats={}
for name,d in [('form',9),('prior',201),('joint',393)]:
    guard()
    w,b,e=fit(X[:,:d],y,n,3.)
    pack[name]=w;pack[name+'_b']=b
    stats[name]=dict(parameters=w.size+b.size,relative_residual=e,lambda_ridge=3.)
save('probe',**pack)
record('fit',stats)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=3,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
