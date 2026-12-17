"""V1111. Read all numeric inputs on two rebalanced heads. Flip only the signed components of each and the direction-only head. Five passes plus one repeat slice."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==6 and plan['solve_cap']==0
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

X=load(1107,'dev')['X'];W=dict(load(1110,'weights'));u=load(1108,'weights')
assert X.shape==(153559,594) and set(W)=={'quarter','balanced','quarter_b','balanced_b'}
W.update(signed=u['signed'],signed_b=u['signed_b'])
out={}
for name in ('balanced','quarter','signed_flip','balanced_flip','quarter_flip'):
    key=name.split('_')[0];v=[]
    for i in range(0,len(X),1024):
        guard()
        A=X[i:i+1024]
        if name.endswith('_flip'):
            A=A.copy();A[:,393:]*=-1
        q=A@W[key]+W[key+'_b'];assert np.isfinite(q).all()
        v.append(q.argmax(1).astype('i2'))
    out[name]=np.concatenate(v)
assert np.array_equal(out['quarter'][:1024],(X[:1024]@W['quarter']+W['quarter_b']).argmax(1))
save('pred',**out)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=6,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
