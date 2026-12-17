"""V1357. Fit four 64-dimensional fuzzy context readings at equal output width on shared training triples before inspecting dev. Include matched permutation."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==8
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
from radius_ed_v1356 import source,transform
from metric_ed_v1231 import learn
t=dict(load(1354,'objective'));data=dict(load(1356,'encoded'))
tri,w=t['trip'],t['weight'];X=data['X'][data['a']]
assert tri.shape==(98094,3) and X.shape==(23822,786)
assert np.all(t['control'][:,0]==tri[:,0]) and np.array_equal(np.sort(t['control'][:,1:],1),np.sort(tri[:,1:],1))
results={};model={}
for name in ('near','sentence','doc','sign'):
    guard()
    F=source(X,name)
    T=t['control']if name=='sign'else tri
    tick(solve=2)
    W,q=learn(F,T,w,guard)
    assert W.shape==(F.shape[1],64) and np.isfinite(W).all()
    model[name]=W;model[name+'_mu']=F.mean(0)
    tick()
    Z=transform(X,model,name)
    assert np.allclose(transform(X[:256],model,name),Z[:256],atol=1.e-5)
    def rate(t):
        i,j,k=t.T
        d=(Z[i]*(Z[j]-Z[k])).sum(1)
        return float(np.mean(np.where(abs(d)<=1.e-6,.5,d>0)))
    results[name]=dict(q,width=F.shape[1],fit=rate(T),true=rate(tri))
assert np.array_equal(model['sign_mu'],model['doc_mu'])
save('metric',**model)
record('fit',results)
record('policy',dict(primary='Macro across 504 spellings with the same prior and form, 6568 directional triplets. Report all 8535 and same-form subgroups by supervised family and held surface. Existing panels. Primary doc vs near and V1231 true. Secondary sentence vs near, doc vs sign, preplanned above. No development tuning.',output='Fixed V1232 reader training contract, 1662 unmasked English hypernyms. Correct BOTH on the existing 2800 switched pairs and retention on same-target pairs, top-1 all and covered. No new role network adoption on lexical scores. Measure gains and losses.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
