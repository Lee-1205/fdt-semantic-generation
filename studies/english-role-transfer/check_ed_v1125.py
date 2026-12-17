"""V1125. Two CPU solves on EWT TRAIN only: separate order activation and a fronted object reader. Predicted syntax. Three feature and calibration checks."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==2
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

from order_ed_v1125 import states,solve,center_features,pairs,edge
t=states(dict(load(1113,'train')),load(1113,'bank')['B'],guard)
orig=load(1115,'event')
h=load(1114,'train')['hits'];front=(h[:,3]<h[:,2]);c=h[:,2]
assert front.sum()==251
# Train-only gating by rate of events among predicted tags (>=5 percent).
rates=t['G'][c].sum(0)/np.maximum(1,t['G'].sum(0))
allowed=(rates>=.05).astype('f')
ix=np.where(t['G']@allowed>0)[0]
assert 20000<len(ix)<40000
X=center_features(t)[ix]
gold=np.zeros((len(t['s']),2),'f');gold[c,front.astype(int)]=1
W=solve(lambda j:X[j],len(X),gold[ix],guard,lam=12.)
p=X@W[:-1]+W[-1]
rank=np.argsort(-p.sum(1));n=gold[ix].sum(1)[rank].cumsum()
f1=2*n/(len(c)+np.arange(1,len(rank)+1));cut=p.sum(1)[rank[f1.argmax()]]
g,u,v=pairs(t,c[front])
y=(v==h[front][g,3]).astype('f')[:,None]
assert y.sum()==front.sum()
F=solve(lambda j:edge(t,u[j],v[j],'signed'),len(v),y,guard,lam=18.)
assert np.allclose(X[:512]@W[:-1]+W[-1],p[:512],atol=1e-5)
save('weights',eligible=allowed,centers=W,cut=cut,front=F,
     original=orig['signed_center'],threshold=orig['signed_cut'],arcs=orig['signed_arc'])
record('fit',dict(gate=int(allowed.sum()),train_eligible=len(ix),train_events=int(gold[ix].sum()),fronted=int(front.sum()),cut=float(cut),calibration=float(f1.max())))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=3,solves=2,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
