"""V1800. Build an external dictionary and association bank without any natural tagged training contexts"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==95 and plan['solve_cap']==0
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
from components_ed_v1096 import unit
def fit(shuffle):
    # Test whether learned semantic geometry matters at fixed lexical identity.
    data=dict(load(1791,'observed'));vectors=dict(load(1528,'vectors'))
    code=vectors['membership'];weight=vectors['weight'].astype('f')
    if shuffle:
        r=np.random.default_rng(1792).permutation(len(code))
        code=code[r];weight=weight[r]
    weight=unit(weight)
    K=len(code)
    x,y=data['pairs'].T;ids,k=np.unique(y,return_inverse=True);k=k.ravel()
    v,u,f=data['v'],data['obj'],data['count']
    fv=np.bincount(v,weights=f,minlength=K);fu=np.bincount(u,weights=f,minlength=K)
    scale=(np.log1p(f)*np.maximum(0,np.log((f+.01)*f.sum()/((fv[v]+1)*(fu[u]+1))))).astype('f')
    def sumvec(a,b,c,n):
        A=np.zeros((n,1024),'f')
        for l in range(0,len(a),32768):
            tick();s=slice(l,l+32768)
            np.add.at(A,(a[s,None],code[b[s]]),weight[b[s]]*c[s,None])
        return A
    def center(a,b,c,n):
        Z=sumvec(a,b,c,n)
        Z-=cumsum(a,c,n)[:,None]*mu
        return unit(Z)
    def cumsum(a,c,n):return np.bincount(a,weights=c,minlength=n).astype('f')
    mu=sumvec(np.zeros(K,'i'),np.arange(K),fu/fu.sum(),1)
    group=center(v,u,scale,K)
    bag=np.zeros((len(ids),1024),'f')
    a,t,b,c=data['samples'].T
    assert np.all(np.isin(t,ids))
    assert np.array_equal(np.unique(a),np.arange(4))
    for s in [0,1,3]: # omit every natural document before calibration
        sel=a==s;count=np.bincount(b[sel],weights=c[sel],minlength=K)
        idf=np.log1p(count.sum()/(1+count)).astype('f')
        bag+=center(np.searchsorted(ids,t[sel]),b[sel],(np.log1p(c[sel])*idf[b[sel]]).astype('f'),len(ids))
    seed=unit(bag);del bag
    # Mixture responsibilities conditional on verb and inferred patient only.
    offsets=np.r_[0,np.cumsum(np.bincount(x,minlength=K))]
    obs=np.flatnonzero((scale>0)&(np.diff(offsets)[v]>0))
    out=np.zeros((len(x),1024),'f');counts=np.zeros(len(x),'f')
    mean=seed@mu[0]
    H=np.zeros((K,1024),'f');H[np.arange(K)[:,None],code]=weight
    lens=np.maximum(1.e-7,np.linalg.norm(H-mu,axis=1))
    for lo in range(0,len(obs),4096):
        tick();z=obs[lo:lo+4096];g=v[z]
        sizes=np.diff(offsets)[g];first=sizes.cumsum()-sizes
        entry=np.repeat(offsets[g]-first,sizes)+np.arange(sizes.sum())
        source=np.repeat(z,sizes);patient=u[source];target=k[entry]
        q=((seed[target[:,None],code[patient]]*weight[patient]).sum(1)-mean[target])/lens[patient]
        score=12*q
        mass=np.exp(score-np.repeat(np.maximum.reduceat(score,first),sizes))
        prob=mass/np.repeat(np.add.reduceat(mass,first),sizes)
        assert np.allclose(np.add.reduceat(prob,first),1,atol=.0001)
        r=scale[source]*prob
        np.add.at(out,(entry[:,None],code[patient]),weight[patient]*r[:,None])
        np.add.at(counts,entry,r)
    out-=counts[:,None]*mu
    A=unit(out)
    assert np.isfinite(A).all() and np.isfinite(seed).all()
    # Only this bank of learned vectors passes into the decision experiment.
    save('random' if shuffle else 'trained',ids=ids,prior=seed.astype('f2'),group=group.astype('f2'),
        split=A.astype('f2'),count=counts,mu=mu,active=fv>0)
    return dict(seeds=int(seed.any(1).sum()),entries=int(A.any(1).sum()),rows=len(obs),roles=len(ids),
        positive=int((fv>0).sum()),total_weight=float(counts.sum()))
record('fit',fit(False))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
