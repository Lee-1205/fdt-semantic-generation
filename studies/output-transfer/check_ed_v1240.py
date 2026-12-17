"""V1240. Test label sharing using the existing fuzzy table and a signed geometry control. TRAIN only."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+5*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==4 and plan['solve_cap']==2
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

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



from share_ed_v1240 import build,geometry,project,arms
from product_ed_v1232 import features,weights
def fit():
    d=load(1096,'model');roots=read(1096,'roots');vocab=read(1101,'vocab')
    index={k:i for i,k in enumerate(roots)}
    pick=np.array([index.get(k,-1)for k in vocab])
    ok=pick>=0
    assert ok.sum()==1402 and len(pick)==1662
    U=build(d['soft'][pick],d['D']);U[~ok]=0.
    guard()
    Q=geometry(U,ok)
    assert np.allclose(np.linalg.norm(Q,axis=1),ok,atol=1.e-5)
    sign=np.random.default_rng(1240).choice([-1.,1.],len(Q)).astype('f')
    g=Q@Q.T;np.fill_diagonal(g,0)
    assert np.array_equal(g,g.T)or np.allclose(g,g.T,atol=1e-6)
    s=load(1232,'matrix')
    W=s['true'];b=s['true_b']
    # Direct fit for an independent numerical equivalence check.
    T=load(1101,'targets');y=T['y'];u=Q[y]
    X=load(1107,'fit')['X'];z=features(X,dict(load(1231,'basis')),'true',weights())
    assert z.shape==(48797,1106)
    mu=z.mean(0,dtype='d');A=np.eye(1106)*3.;B=np.zeros((1106,192))
    for j in range(0,len(X),1024):
        guard();k=slice(j,j+1024)
        F=z[k].astype('d')-mu;A+=F.T@F;B+=F.T@u[k]
    guard()
    Y=np.linalg.solve(A,B)
    err=float(np.linalg.norm(Y-W@Q)/np.linalg.norm(Y))
    assert err<2.e-6 and np.max(abs(u.mean(0,dtype='d')-mu@Y-b@Q))<1.e-6
    assert np.allclose(W@g,project(W,Q),atol=1.e-6)
    arm=arms(W,b,Q,sign)
    assert all(np.array_equal(t[:,~ok],W[:,~ok])for t in arm.values())
    assert all(abs(np.linalg.norm(arm[k]-W)/np.linalg.norm(W)-.5)<1.e-5 for k in ['shared','flip'])
    assert np.allclose(arm['shared'][:8],arms(W,b,Q,sign)['shared'][:8])
    assert np.allclose((W*sign)@g*sign,project(W,Q*sign[:,None]),atol=2e-6)
    save('code',U=Q,sign=sign)
    record('contract',dict(available=int(ok.sum()),train=int(ok[y].sum()),labels=len(ok),n=len(y),bias='unchanged',
        train_error=err,negative=int((sign[ok]<0).sum()),d=192,scale=.5,root_count=len(roots),rank=int(np.linalg.matrix_rank(Q)),
        train_ids_seen_only_in_fit=True,diagnostics=['all','supported','withheld_supported','strict_novel_supported','fit_seen','swap_different']))
fit()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=2,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
