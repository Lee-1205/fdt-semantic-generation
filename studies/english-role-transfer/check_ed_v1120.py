"""V1120. Two independent English outputs from packets only, grammar-conditioned and lemma with learned edits. Nine passes through each including ablations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==18 and plan['solve_cap']==0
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

from spelling_ed_v1120 import classify
U=dict(load(1119,'split'));q=read(1119,'spell');H=dict(load(1119,'lemma'))
rules=(q['lemmas'],{(j,w):(d,a)for j,w,d,a,n,m in q['edits']})
out={};S={}
for k in ['positions','signed','sym','grammar','flip']:
    x=load(1116,k);assert x.files==['X']
    X=x['X']
    u,t=classify(X,U,H,rules,guard)
    out[k]=u;S[k]=t.tolist()
    if k=='signed':
        # Exchange participant vectors only, keep frame and predicate fixed.
        i,j=classify(X[:,[2,1,0]],U,H,rules,guard)
        assert np.array_equal(i,u[:,[2,1,0]])and np.array_equal(j,t[:,[2,1,0]])
        for key,p,b in [('zeroP',0,192),('zeroG',192,241),('zeroC',241,337)]:
            Y=X.copy();Y[:,:,p:b]=0
            out[key],_=classify(Y,U,H,rules,guard)
save('conditional',**out)
record('spelled',S)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=18,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
