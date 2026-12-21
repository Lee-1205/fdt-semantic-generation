"""V1739. Object exclusion before marginals, crossed evidence and noun-level permutation controls"""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1010 and plan['solve_cap']==0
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
def run():
    g=dict(load(1732,'link')); q=dict(load(1735,'pool')); d=dict(load(1528,'vectors'))
    P=d['prior'];V=len(P)
    ids={u.tobytes():k for k,u in enumerate(P)}
    r=np.array([ids.get(w.tobytes(),-1)for w in q['query']])
    assert q['ok'].all() and min(r)>=0
    roots,J=np.unique(r,return_inverse=True);J=J.reshape(-1)
    alt=q['alternatives'];candidate,I=np.unique(alt,return_inverse=True);I=I.reshape(alt.shape)
    assert np.array_equal(I[::2],I[1::2])
    # Remove every occurrence before any marginal, PMI or mean vector.
    keep=~np.isin(g['obj'],roots)
    v,o,c=[g[k][keep]for k in ('v','obj','f')]
    N=np.bincount(o,weights=c,minlength=V)
    assert not N[roots].any()
    val=np.log1p(c)*np.maximum(0,np.log((c+.01)*c.sum()/((N[o]+1)*(1+np.bincount(v,weights=c)[v]))))
    X=np.zeros((len(candidate),V),'f')
    a=np.isin(v,candidate)
    X[np.searchsorted(candidate,v[a]),o[a]]=val[a]
    assert not X[:,roots].any()
    def classify(Z):
        tick()
        M=unit(Z-(Z.T@(N/N.sum())).astype('f'))
        return (M[roots]@unit(X@M).T)
    L=classify(P)
    A=np.zeros((V,1024),'f')
    A[np.arange(V)[:,None],d['membership']]=d['weight']
    methods=['prior','residual','membership','swap','constant']
    freq=np.bincount(v,weights=c,minlength=V)[candidate]
    def choose(z):
        tick()
        h=z[np.arange(len(I))[:,None],I]
        idx=h.argmax(1);idx[h[:,0]==h[:,1]]=-1
        return idx
    base=L[J];cross=J[np.arange(len(r))^1]
    scores=[base,classify(d['residual'])[J],classify(A)[J],L[cross],np.tile(freq,(len(J),1))]
    pred=np.array([choose(e)for e in scores])
    assert np.array_equal(pred[3],pred[0,np.arange(len(r))^1])
    assert np.isfinite(scores).all()
    rng=np.random.default_rng(1739)
    permutations=np.stack([rng.permutation(len(roots)) for _ in range(999)])
    control=np.stack([choose(L[perm[J]]) for perm in permutations])
    save('scores',pred=pred,control=control,permutations=permutations,roots=roots,J=J,I=I,
         X=X,candidate=candidate,base=base,transfer=L,open_choice=base.argmax(1))
    record('protocol',dict(methods=methods,observed=len(roots),kept_pairs=len(o),counts=int(c.sum()),tested=len(r),choices=len(candidate)))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
