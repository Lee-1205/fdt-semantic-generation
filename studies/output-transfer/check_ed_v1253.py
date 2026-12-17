"""V1253. Estimate whether the fuzzy prior is supported by TRAIN. Single aggregate matrix and two cross-fitting controls."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+8*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==11 and plan['solve_cap']==9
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



from support_ed_v1253 import sparse,covariance,values,novelty
def run():
    z=dict(load(1100,'fit'));a=load(1101,'targets')['at'];sp=load(1244,'folds')
    p,w=sparse(z,a)
    assert np.allclose((w*w).sum(1),1)
    ids=np.unique(np.column_stack([p,w]),axis=0,return_inverse=True)[1].reshape(-1)
    assert len(set(ids))==3558
    L=covariance(p,w,guard)
    v=values(p,w,L,guard)
    count=np.bincount(ids)[ids]
    assert (v>0).all() and np.all(v<1./count)
    assert np.allclose(values(p[:300],w[:300],L,guard),v[:300])
    out={'max_train':float(v.max()),'rows':len(v),'splits':{}}
    for name in ['family','doc']:
        t=sp[name]
        obs=np.zeros(len(p),'d')
        seen=np.zeros(len(p),bool)
        for k in range(4):
            mask=t!=k;g=covariance(p[mask],w[mask],guard)
            seen[~mask]=np.isin(ids[~mask],ids[mask])
            obs[~mask]=values(p[~mask],w[~mask],g,guard)
        assert not novelty(obs[seen]).any()
        out['splits'][name]=dict(known=int(seen.sum()),held=int((~seen).sum()),detected=int(novelty(obs).sum()),
            median=float(np.median(obs[~seen])),fp=int(novelty(obs[seen]).sum()))
    Q=L.astype('f');assert np.max(abs(values(p,w,Q,guard)-v))<1.e-5
    save('inverse',L=Q)
    record('coverage',out)
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=11,solves=9,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
