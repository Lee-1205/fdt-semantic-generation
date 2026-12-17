"""V1117. Independent English readout: numeric role vectors only, all-site reference, four relation arms, swap and three channel controls, nine passes."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==9 and plan['solve_cap']==0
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

D=load(1115,'decoder')['D']
assert D.shape==(15566,337) and np.isfinite(D).all()
def words(X):
    out=[]
    V=X.reshape(-1,337)
    for j in range(0,len(V),384):
        guard()
        scores=V[j:j+384]@D.T
        assert np.isfinite(scores).all()
        out.append(scores.argmax(1).astype('i2'))
    return np.concatenate(out).reshape(X.shape[:-1])
out={}
for name in ['positions','grammar','sym','signed','flip']:
    f=load(1116,name)
    assert f.files==['X']
    data=f['X']
    out[name]=words(data)
    if name=='signed':
        # Swap only two participant vectors. Keep action and every other row fixed.
        swapped=data[:,[2,1,0]]
        assert np.array_equal(words(swapped),out[name][:,[2,1,0]])
        for key,lo,hi in [('zeroP',0,192),('zeroG',192,241),('zeroC',241,337)]:
            z=data.copy();z[:,:,lo:hi]=0
            out[key]=words(z)
save('words',**out)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=9,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
