"""V1532. Project residual fuzzy inputs onto ordered neighbor distributions from prior train only. Shuffled fit control."""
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
    assert free>105*2**30+65*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==2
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
# Unsupervised ordered context. The fitting branch may use only historical train tokens and roots.
# Collocate counts are directed by side and distance. No synonym or antonym pairs here.
from read_ed_v1102 import unit
def ordered():
    o=load(979,'rows')['o']
    q=dict(load(1096,'model'));steps=load(979,'rows')['x']
    assert len(steps)==14613664 and len(o)==1788209
    n=len(q['lex']);ids=q['address'][steps].astype('i')
    assert ids.min()==-1 and ids.max()<n
    counts=np.bincount(ids[ids>=0],minlength=n)
    # Role- and position-specific context columns. Use a deterministic frequent-word table,
    # then a signed random projection. Eval pairs and spellings are inaccessible.
    columns=np.argsort(-counts,kind='stable')[:2048]
    index=np.full(n+1,-1,'i');index[columns]=np.arange(len(columns))
    end=np.repeat(o[1:].astype('i'),np.diff(o))
    H=[];total=[]
    rng=np.random.default_rng(1532)
    for j in [1,2]:
        for reverse in (0,1):
            tick()
            raw=np.zeros((n,len(columns)),'f')
            for start0 in range(0,len(ids)-j,200000):
                guard()
                at=np.arange(start0,min(start0+200000,len(ids)-j),dtype='i')
                a,b=ids[at+j*reverse],ids[at+j*(1-reverse)]
                k=index[b];m=(a>=0)&(a!=b)&(k>=0)&(at+j<end[at])
                np.add.at(raw,(a[m],k[m]),1.)
            total.append(int(raw.sum()))
            a,k=np.nonzero(raw>1)
            scale=raw.sum(0)**.75
            freq=raw[a,k]
            marg=raw.sum(1)
            raw[raw==1]=0.
            raw[a,k]=np.maximum(0,np.log(freq*scale.sum()/(marg[a]*scale[k])))*np.sqrt(freq/(freq+8.))
            # Only cells with count >= 2 are retained.
            H.append(unit(raw@rng.standard_normal((len(columns),128),dtype='f')))
    U=unit(np.column_stack(H))
    X=load(1528,'vectors')['residual'].astype('d')
    fit=load(1163,'projection')['train'].astype(bool)&(counts>=25)&(np.linalg.norm(U,axis=1)>.99)
    assert fit.sum()>2000
    Z=X[fit];T=U[fit]
    P=Z.T@Z+np.eye(192)
    maps={}
    for key,A0 in [('ordered',T),('shuffle',T[rng.permutation(len(T))])]:
        tick(1,1)
        W=np.linalg.solve(P,Z.T@A0)
        Y=unit(X@W).astype('f')
        assert np.isfinite(Y).all()
        maps[key]=W.astype('f')
        tick()
        save(key,Z=Y)
    save('maps',fit=fit,**maps)
    record('report',dict(train=int(fit.sum()),pairs=total,dimension=U.shape[1],support=25,columns=2048,decay=1.0))
ordered()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
