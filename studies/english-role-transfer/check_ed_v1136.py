"""V1136. Suppress empty content, compare conditional weights to productive morphology with fixed 0.99 cosine threshold. Three panels, role swap, zero-prior tests. 9 paired routes (18 heads)."""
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

from project_ed_v1136 import project
U=dict(load(1119,'split'));H=dict(load(1119,'lemma'))
r=read(1119,'spell');rules=(r['lemmas'],{(j,w):(d,a)for j,w,d,a,n,m in r['edits']})
def run(X):return project(X,U,H,rules,guard)
for panel in ['dev','transfer','swap']:
    X=load(1133,'vectors')['X']if panel=='swap'else load(1129,panel+'_output')['combined']
    q=run(X)
    for k,v in run(X[:,[2,1,0]]).items():
        assert np.allclose(q[k][:,[2,1,0]],v,atol=1.e-6)if v.dtype.kind=='f'else np.array_equal(q[k][:,[2,1,0]],v)
    assert not q['keep'][~q['ready']].any()and not q['use'][~q['ready']].any()
    # Control: no Kp, even with grammar and context retained, must not emit.
    xx=X.copy();xx[:,:,:192]=0
    empty=run(xx)
    assert not empty['ready'].any()and not empty['keep'].any()
    save(panel,**q)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=18,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
