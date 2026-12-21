"""V1642. Fit range-specific sense evidence on five training folds, excluding identical priors and other documents."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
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
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+94*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==205 and plan['solve_cap']==5
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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

from range_ed_v1642 import spaced,extract,fit,unit,SCALES,RANGES
def check_ranges():
    # Compare each aggregation to literal loops at endpoints and resets.
    rng=np.random.default_rng(1642)
    doc=np.repeat([1,4,7],[93,68,11])
    o=np.r_[0,rng.integers(1,34,len(doc)).cumsum()]
    p=np.arange(o[-1]);s=np.searchsorted(o,p,side='right')-1
    index=rng.integers(0,32,len(p));v=rng.normal(size=(32,6)).astype('f')
    v[0]=0
    X,d=spaced(index,v,o,doc,s,p,guard)
    err=[]
    for k,(lo,hi) in enumerate([(0,0),(1,3),(4,16),(17,64)]):
        tick();acc=[]
        for q in p[::7]:
            m=(doc[s]==doc[s[q]])&(s[q]-s>=lo)&(s[q]-s<=hi)&(index!=index[q])
            if k==0:m&=abs(p-q)>5
            acc.append(v[index[m]].sum(0,dtype='d'))
        err.append(float(np.abs(unit(np.array(acc))-X[k][::7]).max()))
    assert max(err)<1e-6
    return err
def main():
    err=check_ranges()
    part=dict(load(1576,'partition'))
    z=dict(load(1100,'fit'));b=dict(load(1354,'boundaries'));B=load(1113,'bank')['B']
    X,d,doc,prior=extract(z,b,part['positions'],B,tick,guard)
    assert np.array_equal(doc,part['doc']) and all(np.isfinite(t).all() for t in X)
    del z
    bank={k:load(1571,'bank')[k] for k in ('o','valid')}
    prev=load(1576,'readout')
    M,meta=fit(X,part,bank,load(1571,'audit')['h'],prev['gloss'],tick)
    drift=float(np.max(abs(M['coef'][0,:17]-prev['coef'][1])))
    assert drift<1.e-6 and np.array_equal(M['cnt'],prev['cnt'])
    save('readout',**M,**prior)
    record('fit',dict(scales=SCALES,prior_patterns=len(prior['counts']),docs=len(set(doc)),
        depth=np.bincount(np.searchsorted([0,3,16,64],d)).tolist(),boundary_max_error=err,local_max_error=drift,
        positions=len(doc),train_only=True,local_rows=5,primary='past64',compare=['local','drop_history','foreign_history'],**meta))
main()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
