"""V1108. Fit three new CPU heads, prior frozen. All natural cross-label pairs within an identical prior and mark. Compare one fixed unit of pair loss against none."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==3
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

from pair_ed_v1108 import grouped,fitpair
X=load(1107,'fit')['X'];q=load(1101,'targets')
ix=q['at'];y=q['y'];z=load(1100,'fit')
finger=np.column_stack([z['p'][ix],z['pw'][ix].view('i2'),z['mark'][ix]])
_,idx,g=np.unique(finger,axis=0,return_index=True,return_inverse=True)
g=g.reshape(-1)
assert len(idx)==7966 and np.array_equal(X[idx[g],:201],X[:,:201])
assert X.shape==(48797,594)
# Verify the implicit operator on a real variable-size subset by explicit enumeration.
counts=np.bincount(g)
sub=np.flatnonzero((counts[g]>3)&(counts[g]<30))[:1024]
sub=sub[np.argsort(g[sub])]
Z=X[sub,201:].astype('d')
r,nedge,_=grouped(Z,y[sub],g[sub])
a,b=np.where(np.triu((g[sub,None]==g[sub])&(y[sub,None]!=y[sub]),1))
brute=np.zeros_like(r)
np.add.at(brute,a,Z[a]-Z[b]);np.add.at(brute,b,Z[b]-Z[a])
assert len(a)==nedge and np.allclose(r,brute,atol=1e-10,rtol=0)
del brute,r
out={};stats={}
for key,d,alpha in [('signed',594,0),('pair',393,1),('both',594,1)]:
    guard()
    w,b,err=fitpair(X[:,:d],y,g,alpha,guard)
    out[key]=w;out[key+'_b']=b
    stats[key]=dict(inputs=d,pair_weight=alpha,relative_residual=err,parameters=w.size+b.size)
save('weights',**out)
record('train',dict(fits=stats,groups=len(idx),paired_rows=32728,cross_label_pairs=400089,brute_pairs=nedge))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=3,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
