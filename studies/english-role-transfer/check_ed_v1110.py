"""V1110. Rebalance pair graph by group size at identical total trace, plus a quarter-strength control. Two new CPU solves, unchanged upstream."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==2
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

from pair_ed_v1108 import grouped
X=load(1107,'fit')['X'];q=load(1101,'targets')
ix=q['at'];y=q['y'];z=load(1100,'fit')
finger=np.column_stack([z['p'][ix],z['pw'][ix].view('i2'),z['mark'][ix]])
_,idx,g=np.unique(finger,axis=0,return_index=True,return_inverse=True)
g=g.reshape(-1)
assert len(idx)==7966 and np.array_equal(X[idx[g],:201],X[:,:201])
assert X.shape==(48797,594)

cnt=np.bincount(g);ng=cnt[g]
k=np.unique(np.column_stack([g,y]),axis=0,return_inverse=True)[1].reshape(-1)
degree=ng-np.bincount(k)[k]
assert degree.sum()==800178
def measure(d):
    v=np.bincount(g,d);ix=np.argsort(-v)
    return dict(row_ess=float(d.sum()**2/(d@d)),peak=float(d.max()/d.mean()),
        top10=float(v[ix[:10]].sum()/d.sum()),share=float(cnt[ix[:10]].sum()/len(y)),top1=float(v.max()/d.sum()))
# 1/group_size is constant within each group, hence the Laplacian remains symmetric.
# Fix the total graph trace n for a clean comparison against the prior 1x condition.
stats=dict(unweighted=measure(degree.astype('d')),balanced=measure(degree/ng))
x=X.astype('d');mu=x.mean(0);x-=mu
guard()
a=x.T@x;a.flat[::len(a)+1]+=3.
b=np.zeros((1662,x.shape[1]),'d');np.add.at(b,y,x)
l,N,active=grouped(x[:,201:],y,g)
scale=len(x)/(degree/ng).sum()
l*=scale/ng[:,None]
assert np.max(abs(l.sum(0)))<1.e-5
diff=x[:,201:].T@l
assert np.max(abs(diff-diff.T))<1.e-5
q=np.zeros((1662,l.shape[1]),'d');np.add.at(q,y,l)
guard()
# Check the weighted operator against direct enumeration over entire real groups.
keep=(ng>=3)&(ng<=6)&(g<600)
ix=np.flatnonzero(keep);assert len(ix)>25
i,j=np.where(np.triu((g[ix,None]==g[ix])&(y[ix,None]!=y[ix]),1))
s=x[ix,201:];d=(s[i]-s[j])*(scale/ng[ix[i],None])
h=np.zeros_like(s);np.add.at(h,i,d);np.add.at(h,j,-d)
assert len(i)>0 and np.allclose(l[ix],h,atol=1e-7,rtol=0)
stats.update(brute=int(len(i)),normalized_trace=float((scale*degree/ng).sum()),scale=scale)
weights={}
for key,weight in [('balanced',1.),('quarter',.25)]:
    guard()
    lhs=a.copy();lhs[201:,201:]+=diff*weight
    rhs=b.copy();rhs[:,201:]+=q*weight
    W=np.linalg.solve(lhs,rhs.T)
    err=float(np.linalg.norm(lhs@W-rhs.T)/np.linalg.norm(rhs))
    assert err<1e-8
    bias=np.bincount(y,minlength=1662)/len(y)-mu@W
    weights[key]=W.astype('f');weights[key+'_b']=bias.astype('f')
    stats[key+'_residual']=err
save('weights',**weights)
record('influence',stats)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=2,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
