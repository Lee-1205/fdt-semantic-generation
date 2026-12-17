"""V1359. Blind to labels, infer lexical predictions and contrast codes on all observed development positions including counterfactual controls."""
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
    assert free>105*2**30+88*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1052 and plan['solve_cap']==0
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
from radius_ed_v1356 import extract,transform,design
from product_ed_v1232 import weights
def run():
    z=dict(load(1100,'dev'));meta=dict(load(1355,'boundaries'))
    o=meta['o'];doc=meta['doc'];B=load(1113,'bank')['B']
    m=dict(load(1357,'metric'));W=dict(load(1358,'readout'));w=weights()
    N=153559
    tick()
    X=extract(z,B,o,doc,np.arange(N),guard)
    assert X.shape==(N,786)and np.isfinite(X).all()
    assert np.array_equal(X[:,:594],load(1107,'dev')['X'])
    first=np.r_[True,np.diff(doc)!=0]
    assert not np.any(X[np.repeat(first,np.diff(o)),690:])
    ii=np.flatnonzero(doc==doc[np.flatnonzero(first)[1]])
    idx=np.arange(o[ii[0]],o[ii[-1]+1]);part={k:a[idx] for k,a in z.items()}
    tick()
    test=extract(part,B,np.r_[0,np.diff(o)[ii].cumsum()].astype(o.dtype),doc[ii],np.arange(len(idx)),guard)
    assert np.allclose(X[idx],test,atol=2.e-6)
    finger=np.column_stack([z['p'],z['pw'].view(np.int16),z['mark']]).astype('<i2')
    s=finger.view('V'+str(finger.shape[1]*2)).reshape(-1)
    order=np.lexsort((np.random.default_rng(1103).random(len(s)),s))
    uniq=np.r_[0,1+np.flatnonzero(s[order[1:]]!=s[order[:-1]]),len(s)]
    swap=np.empty(len(s),'i');swap[order]=np.roll(order,1)
    swap[order[uniq[:-1]]]=order[uniq[1:]-1]
    assert np.array_equal(s,s[swap]) and np.array_equal(np.sort(swap),np.arange(len(s)))
    base=['near','sentence','doc','sign']
    codes={k+'_code':np.empty((N,64),'f2')for k in base}
    pred={k:np.empty(N,'i2')for k in base+['switch','no_prev','local_only']}
    for j in range(0,N,1024):
        sl=slice(j,j+1024);q=X[sl]
        for k in pred:
            tick()
            name=k if k in base else 'doc'
            Q=q
            if k=='switch':
                Q=X[swap[sl]]
                assert np.array_equal(Q[:,:201],q[:,:201])
            if k in ('no_prev','local_only'):
                Q=q.copy();Q[:,690 if k=='no_prev' else 594:]=0
            U=transform(Q,m,name)
            y=design(q,U,w)@W[name]+W[name+'_bias']
            assert np.isfinite(y).all()
            pred[k][sl]=y.argmax(1)
            if k in base:codes[k+'_code'][sl]=U
    same=swap==np.arange(N)
    assert np.array_equal(pred['switch'][same],pred['doc'][same])
    save('pred',**codes,**pred,swap=swap)
    record('isolation',dict(n=N,first=int(first.sum()),standalone=int(len(idx)),features=786,controls=3))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
