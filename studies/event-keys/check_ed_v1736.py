"""V1736. Condition word selection on a patient with all observed object roots excluded"""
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
    assert free>82*2**30+512*2**20+14*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==15 and plan['solve_cap']==0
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
def compute():
    g=dict(load(1732,'link'));q=dict(load(1735,'pool'))
    P=load(1528,'vectors')['prior'];v,n,c=g['v'],g['obj'],g['f']
    V=len(P);ids={w.tobytes():i for i,w in enumerate(P)}
    r=np.array([ids.get(w.tobytes(),-1)for w in q['query']]);alts=q['alternatives']
    ok=(r>=0)&q['ok'];assert np.array_equal(ok,q['ok'])
    # All observed patient roots suppressed globally, including non-tested verb pairs.
    held=np.isin(n,np.unique(r[ok]))
    candidate=np.unique(alts)
    valid=np.isin(v,candidate)
    N=np.bincount(n,weights=c,minlength=V)
    w=np.maximum(0,np.log((c+.01)*c.sum()/((N[n]+1)*(1+np.bincount(v,weights=c)[v]))))
    val=np.log1p(c)*w
    co=np.zeros((len(candidate),V),'f')
    co[np.searchsorted(candidate,v[valid]),n[valid]]=c[valid]
    freq=co.sum(1)
    I=np.searchsorted(candidate,alts)
    first=co[I,r[:,None]]
    rng=np.random.default_rng(1736)
    def summarize(keep):
        kk=valid&keep
        X=np.zeros_like(co)
        X[np.searchsorted(candidate,v[kk]),n[kk]]=val[kk]
        return X
    X=summarize(~held);allX=summarize(np.ones(len(n),bool))
    assert not X[:,r[ok]].any()
    def cosine(x,Z,query):
        tick()
        return np.einsum('nkj,nj->nk',unit(x@Z)[I],query)
    sim=cosine(X,P,q['query'])
    shuf=cosine(X,P[rng.permutation(len(P))],q['query'])
    direct=cosine(allX,P,q['query'])
    z=q['query']@P.T
    # Normalize against the object background and compare positive neighborhoods.
    mu=(P.T@(N/N.sum())).astype('f')
    centered=cosine(X,unit(P-mu),unit(q['query']-mu))
    def kernel(H,Y):
        tick()
        w=np.maximum(H-.45,0)**3
        return (w@unit(Y).T)[np.arange(len(I))[:,None],I]
    smooth=kernel(z,X)
    raw=np.log1p(first/(freq[I]+1)*1e4)
    modes=['frequency','count','full','excluded','shuffle','centered','smooth']
    score=np.stack([freq[I],raw,direct,sim,shuf,centered,smooth])
    assert np.isfinite(score).all()
    pred=score.argmax(2);pred[(score[:,:,0]==score[:,:,1])|(~ok)[None,:]]=-1
    save('decision',pred=pred,weights=score,mask=ok,seen=first,roots=r)
    save('basis',candidate=candidate,X=X.astype('f'),excluded=np.unique(r[ok]))
    record('protocol',dict(methods=modes,excluded_roots=len(set(r[ok])),excluded_pairs=int(held.sum()),excluded_uses=int(c[held].sum()),
        recognized=int(ok.sum()),target='argument-conditioned alternative choice, supplied pair, no task labels',primary='centered'))
compute()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
