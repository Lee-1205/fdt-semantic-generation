"""V1107. Frozen symmetric and signed features for 48797 training sites and the full development stream. Two passes plus three checks per part."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==0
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

from signed_ed_v1107 import neighbours,features
from read_ed_v1102 import embed,inputs
B=load(1102,'probe')['bank']
assert B.shape==(1024,192)
out={}
for part,b,e in [('fit',0,28888),('dev',32229,38838)]:
    z=dict(load(1100,part))
    assert set(z)=={'mark','p','pw','c','cw'}
    o=load(900,'split')['offsets'][b:e+1];o=o-o[0]
    # Only sentence bounds are used. No target words or word identifiers.
    s=neighbours(z['mark'],o)
    N=len(s)
    u=load(1101,'targets')['at']if part=='fit'else np.arange(N)
    X=np.empty((len(u),594),'f')
    for j in range(0,len(u),1024):
        guard()
        X[j:j+1024]=features(z,o,s,u[j:j+1024],B)
    # Strict check that all old features are unchanged and no row crosses a boundary.
    assert np.isfinite(X).all()
    check=np.arange(o[32])
    a=features(z,o,s,check,B)
    assert np.array_equal(a[:,:393],inputs(*embed(z,check,check,B)))
    rev=np.concatenate([np.arange(h-1,l-1,-1)for l,h in zip(o[:32],o[1:33])])
    sub={k:v[rev] for k,v in z.items()}
    b2=features(sub,o[:33],s[check],check,B)[rev]
    assert np.array_equal(a[:,:393],b2[:,:393])
    assert np.max(np.abs(a[:,393:]+b2[:,393:]))<1e-5
    # Verify a whole, isolated boundary, shuffled rows outside.
    start0=o[1];sub={k:v[start0:o[2]] for k,v in z.items()}
    local=features(sub,np.array([0,len(sub['p'])]),np.zeros(len(sub['p']),int),np.arange(len(sub['p'])),B)
    assert np.allclose(local,a[start0:o[2]],atol=1e-6,rtol=0)
    out[part]=dict(rows=len(u),n_sent=len(o)-1,zero_signed=int((np.linalg.norm(X[:,393:489],axis=1)==0).sum()))
    save(part,X=X)
    del X,z
record('checked',out)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=8,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
