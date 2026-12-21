"""V1547. Directional projection with and without train mean correction. Identical input controls and excluded roots."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==3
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



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']

def fit():
    # Weak supervision with continuous signed direction and fixed ridge decay.
    roots=read(1096,'roots')
    exclude=set(read(1546,'excluded'))
    omit=np.array([w in exclude for w in roots])
    assert omit.sum()==40
    h=load(1544,'usage')['hist'].sum(2)
    support=h.sum(1)
    m=(~omit)&(support>=12)
    assert m.sum()>24 and not (omit&m).any()
    y=(h[:,0]-h[:,1])/np.maximum(1,support)
    tab=load(1528,'vectors');rng=np.random.default_rng(1545)
    f=np.floor(np.log2(support[m])).astype('i')
    def shuffle():
        k=np.arange(len(f))
        for b in np.unique(f):
            ix=np.flatnonzero(f==b)
            k[ix]=rng.permutation(ix)
        return k
    order=np.array([np.arange(len(f))]+[shuffle() for _ in range(499)])
    assert np.all(f[order]==f)
    Y=y[m][order].T
    result={}
    for key in ('prior','residual','lexical'):
        x=tab[key][m].astype('d')
        tick(1,1)
        YY=np.column_stack([Y,Y-Y.mean(0)])
        w=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@YY)
        result[key]=w[:,[0,500]].astype('f')
        result[key+'_control']=(tab[key][omit]@w).astype('f')
    save('direction',fit=m,withheld=omit,**result)
    record('report',dict(trained=int(m.sum()),directional_examples=int(support[m].sum()),positive=int((y[m]>0).sum()),negative=int((y[m]<0).sum()),ties=int((y[m]==0).sum())))
fit()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
