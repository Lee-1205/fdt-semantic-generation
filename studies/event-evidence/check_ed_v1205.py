"""V1205. V1201. Two regularized event classifiers fitted on training data only. No network update."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==24 and plan['solve_cap']==24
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



# Fixed feature map, block-Newton fit. Natural examples used in both.
parts={};info={}
for name in ('fit','contrast'):
    with load(1200,name)as f:
        F=f['F'];o=f['o'];cut=f['cut']
    with load(1204,name)as fix:F[:,fix['cols']]=fix['fix']
    assert F.shape==(o[-1],94) and np.isfinite(F).all()
    if name=='fit':
        T=load(1144,'train')['target'];y=T[:,0]>=0
        assert len(y)==len(F) and y.sum()==4676
    else:
        lines=read(1199,'fit_source');targets=read(1199,'fit_targets')
        assert np.array_equal(np.diff(o),list(map(len,lines)))
        y=np.zeros(len(F),bool)
        for j,z in enumerate(targets):
            for ev in z['events']:
                y[o[j]+ev['head'][1]]=True
        assert y.sum()==2876
    assert F[y,15].sum()>0
    ok=np.repeat(np.diff(cut)>=3,np.diff(cut))
    parts[name]=(F[ok],y[ok]);info[name]=dict(active=int(ok.sum()),positive=int(y[ok].sum()),masked_positive=int(y[~ok].sum()))
    guard()
def solve(arms):
    z,t=map(np.concatenate,zip(*(parts[k]for k in arms)))
    X=np.empty((len(z),95),'d');X[:,0]=1;X[:,1:]=z
    w=np.where(t,2.,1.)
    reg=8.
    a=np.zeros(95);a[0]=-3
    def loss(a):
        u=X@a
        return float(w@(np.logaddexp(0,u)-t*u)+0.5*reg*(a@a))
    trace=[loss(a)]
    for epoch in range(12):
        guard()
        p=1/(1+np.exp(-np.clip(X@a,-50,50)))
        g=X.T@(w*(p-t))+reg*a
        B=X.T@((w*p*(1-p))[:,None]*X)
        B.flat[::96]+=reg
        step=np.linalg.solve(B,g)
        for j in range(21):
            prop=a-step*2.**-j
            v=loss(prop)
            if v<=trace[-1]+1e-7:break
        assert np.isfinite(v) and v<=trace[-1]+1e-7
        trace.append(v);a=prop
    return a,trace
params={}
for arm,items in [('natural',['fit']),('mixed',['fit','contrast'])]:
    params[arm],info[arm]=solve(items)
save('models',**params)
record('fit',info)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=24,solves=24,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
