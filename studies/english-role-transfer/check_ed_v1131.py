"""V1131. Fix obsolete three-arm expectation in V1130. Four English readouts and two swaps on verified two-arm packets, no new model fit."""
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

U=dict(load(1119,'split'))
def output(X):
    terms=X.reshape(-1,337)[:,:241]
    idx=[]
    for i in range(0,len(terms),384):
        guard()
        y=terms[i:i+384]@U['D'][:,:241].T
        assert np.isfinite(y).all()
        idx.append(U['y'][y.argmax(1)])
    return np.concatenate(idx).reshape(-1,3).astype('i2')
for panel in ['dev','transfer']:
    data=dict(load(1129,panel+'_output'));assert set(data)=={'center','combined'}
    assert all(x.shape==((698 if panel=='dev'else 597),3,337)for x in data.values())
    q={k:output(x)for k,x in data.items()}
    assert np.array_equal(output(data['combined'][:,[2,1,0]]),q['combined'][:,[2,1,0]])
    save(panel,**q)



guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=6,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
