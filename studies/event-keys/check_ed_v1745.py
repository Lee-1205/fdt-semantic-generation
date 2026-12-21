"""V1745. Joint source and object selection with fixed or corpus-wide output vocabulary"""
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
    assert free>82*2**30+512*2**20+8*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==60 and plan['solve_cap']==0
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
"""Compare source predicate and patient evidence. No query-specific alternatives."""
from components_ed_v1096 import unit
from collections import Counter
# One global candidate vocabulary, alphabetical, shared by every row.
def run():
    d=dict(load(1528,'vectors'));D=dict(load(1705,'meaning'))
    V=d['residual'];P=d['prior'];lex=read(1096,'roots')
    alt='accompany aim approve arrange coach discharge dismiss hand host manage obey prepare pull race repair request sketch stop toss verify'.split()
    small=np.array([lex.index(k) for k in alt])
    x=load(1735,'packet')['roles'];g=dict(load(1732,'link'))
    def index(r):
        table={a.tobytes():k for k,a in enumerate(V)}
        t=np.array([table.get(z.tobytes(),-1) for z in r])
        assert t.min()>=0 and len(table)==len(V)
        return t
    src=index(x[:,5]);obj=index(x[:,6]);held=np.unique(obj)
    keep=~np.isin(g['obj'],held)
    v,n,c=[g[k][keep] for k in ('v','obj','f')]
    N=np.bincount(n,weights=c,minlength=len(V));F=np.bincount(v,weights=c,minlength=len(V))
    assert not N[held].any()
    h=np.log1p(c)*np.maximum(0,np.log((c+.01)*c.sum()/((N[n]+1)*(1+F[v]))))
    Z=unit(P-(P.T@(N/N.sum())).astype('f'))
    C=np.zeros_like(V)
    for k in range(0,len(v),8192):
        tick()
        np.add.at(C,v[k:k+8192],(h[k:k+8192,None]*Z[n[k:k+8192]]).astype('f'))
    C=unit(C)
    large=np.flatnonzero(F>0)
    assert np.isin(small,large).all()
    def cos(a,b):
        tick();return a@b.T
    # An auxiliary supervised arm. Use dictionary sense overlap across the full verb inventory.
    meta=dict(load(1705,'checking'));f=meta['f'];j=meta['h'];senses={}
    for a,b in zip(f,j):senses.setdefault(a,set()).add(b)
    def run_set(pool,name):
        A=cos(Z[obj],C[pool])
        B=cos(P[src],P[pool])
        G=cos(D['combined'][src],D['combined'][pool])
        T=cos(C[src],C[pool])
        tick()
        shared={k:np.array([bool(senses.get(k,set())&senses.get(u,set()))for u in pool]) for k in np.unique(src)}
        U=np.stack([shared[k]for k in src])
        mask=src[:,None]==pool
        def center(a):
            z=a.copy();z[mask]=0
            return (z-z.mean(1,keepdims=True))/(1.e-6+z.std(1,keepdims=True))
        joint=center(A)+.5*(center(B)+center(T))
        guided=center(A)+center(G)
        # Paired intervention: only patient evidence changes, or only the predicate.
        u=np.arange(len(src))^1
        assert np.array_equal(src,src[u])
        mode=dict(object_only=A,verb_only=B,selection_only=T,prior_joint=joint,
            prior_swap=joint[u],gloss=G,gloss_joint=guided,gloss_swap=guided[u],
            gloss_wrong_verb=center(A)+center(np.roll(G,32,axis=0)),label_overlap=U.astype('f')*2+guided)
        data={}
        for k,s in mode.items():
            tick()
            s=s.copy();s[mask]=-1e6
            assert np.isfinite(s).all()
            data[k]=pool[np.argsort(-s,axis=1,kind='stable')[:,:10]]
        save(name,pool=pool,**data)
        return list(mode)
    methods=run_set(small,'small')
    assert methods==run_set(large,'large')
    record('contract',dict(methods=methods,small=len(small),large=len(large),object_exclusion=len(held),
        source_count=len(set(src)),focus='prior_joint',cooccurrence_count=int(c.sum())))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
