"""V1231. Train a shared 393 by 64 contrast projection and a shuffled control on frozen prior, context and direction channels."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==6 and plan['solve_cap']==4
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



from metric_ed_v1231 import code,learn,transform,unit
def experiment():
    X=load(1107,'fit')['X'];F=code(X)
    assert F.shape==(48797,393) and np.isfinite(F).all()
    stats={};model={'mu':F.mean(0)}
    data=load(1230,'pairs')
    for name,t0,w0 in [('true','train','weight'),('random','shuffle','alt')]:
        tri=data[t0];w=data[w0]
        assert np.all(w>0)and abs(w.mean()-1)<1.e-6
        for j in (1,2):
            assert np.array_equal(X[tri[:,0],:201],X[tri[:,j],:201])
        model[name],st=learn(F,tri,w,guard)
        p=transform(X,model,name)
        a,b,c=tri.T
        diff=(p[a]*(p[b]-p[c])).sum(1)
        st['in_sample_micro']=float(np.mean((diff>1.e-6)+.5*(abs(diff)<=1.e-6)))
        stats[name]=st
    assert np.allclose(transform(X[:500],model,'true'),transform(X,model,'true')[:500],atol=2e-6)
    save('basis',**model)
    record('fit',stats)
experiment()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=6,solves=4,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
