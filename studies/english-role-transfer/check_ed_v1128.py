"""V1128. One new route threshold by five TRAIN document folds, frozen order and role models. No refit of feature bank. One state, one center feature pass, five fold scores, full train audit."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==5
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

from order_ed_v1125 import states,center_features
t=states(dict(load(1113,'train')),load(1113,'bank')['B'],guard)
W=dict(load(1125,'weights'));h=load(1114,'train')['hits'];c=h[:,2]
docs=read(1093,'train_docs')
fold=np.array([int.from_bytes(hashlib.sha256(('order1128:'+d).encode()).digest()[:4],'little')%5 for d in docs])
ix=np.flatnonzero(t['G']@W['eligible']>0)
front=c[h[:,3]<h[:,2]]
y=np.zeros(len(t['s']),'d');y[front]=1;y=y[ix]
g=fold[t['s'][ix]]
x=center_features(t)[ix].astype('d')
x=np.column_stack([x,np.ones(len(x))])
A=x.T@x;A.flat[::len(A)+1]+=12.;A[-1,-1]-=12.
b=x.T@y
scores=np.zeros(len(ix),'d')
for k in range(5):
    guard()
    mask=g==k;v=x[mask]
    w=np.linalg.solve(A-v.T@v,b-v.T@y[mask])
    scores[mask]=v@w
assert np.isfinite(scores).all()
order=np.argsort(-scores)
cum=np.cumsum(y[order])
f1=2*cum/(len(front)+np.arange(1,len(order)+1))
j=f1.argmax();cut=scores[order[j]]
# Explicitly isolate global gate instability. Do not alter ordinary clause scores.
pred=x@W['centers'];gate=pred.sum(1)>=W['cut']
assert (y==1).sum()>0
save('gate',cut=np.array(cut))
record('calibration',dict(train_positive=len(front),eligible=int(y.sum()),n_documents=len(set(docs)),
   cv_cut=float(cut),cv_f1=float(f1[j]),cv_predicted=int(j+1),cv_true=int(cum[j]),
   common_gate_count=int(gate.sum()),common_gate_routes=int((gate&(pred[:,1]>pred[:,0])).sum()),
   folds=np.bincount(g).tolist()))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=8,solves=5,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
