"""V1254. Fit the binary co-occurrence of shared prior components. Exclude absent components."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+3*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==10 and plan['solve_cap']==0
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



from edges_ed_v1254 import aggregate,detect
def train():
    z=load(1100,'fit');ix=load(1101,'targets')['at']
    p,w=[z[k][ix]for k in ('p','pw')]
    ids=np.unique(np.column_stack([p,w]),axis=0,return_inverse=True)[1].reshape(-1)
    assert len(set(ids))==3558 and np.all(w>0)
    T=aggregate(p,w,guard)
    assert len(T)==523777 and (detect(p,w,T,guard)==0).all()
    assert np.array_equal(np.unpackbits(np.packbits(T[:-1])),T[:-1])
    out=dict(pairs=int(T[:-1].sum()),train=len(p),total=len(T)-1,split={})
    for name in ('family','doc'):
        t=load(1244,'folds')[name];support=np.zeros(len(p),'i');known=np.zeros(len(p),bool)
        for k in range(4):
            i=t!=k
            tab=aggregate(p[i],w[i],guard)
            support[~i]=detect(p[~i],w[~i],tab,guard)
            known[~i]=np.isin(ids[~i],ids[i])
        assert (support[known]==0).all()
        out['split'][name]=dict(held=int((~known).sum()),known=int(known.sum()),new=int((support>0).sum()),
            errors=int(((support>0)&known).sum()),median=float(np.median(support[~known])))
    save('edges',bits=np.packbits(T[:-1]))
    record('coverage',out)
train()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=10,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
