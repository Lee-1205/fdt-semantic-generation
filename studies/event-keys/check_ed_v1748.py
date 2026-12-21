"""V1748. Disallow unrelated meanings using a corpus-wide supervised sense intersection"""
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
    assert free>82*2**30+512*2**20+6*2**20,('disk',free)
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
        # Hard incidence control. Never give a per-source list or a preferred gold replacement.
        patient=center(A)
        contextual=center(B)+center(G)
        linked=U&~mask
        def restrict(score,eligible):
            return np.where(eligible,score,-1e6)
        # Contrast basic backoff with a gate on the same ambiguous sense inventory.
        mode=dict(sense_prior=restrict(contextual,linked),
            sense_object=restrict(patient,linked),
            sense_joint=restrict(contextual+patient,linked),
            sense_cross=restrict(contextual+patient[uids],linked),
            sense_other=restrict(np.roll(contextual,32,axis=0)+patient,np.roll(linked,32,axis=0)),
            sense_shuffle=restrict(contextual+patient,np.roll(linked,32,axis=0)),
            prior_top=restrict(patient,B>=np.partition(np.where(mask,-1e6,B),-10,axis=1)[:,[-10]]))
        data={}
        for k,s in mode.items():
            tick()
            s=s.copy();s[mask]=-1e6
            assert np.isfinite(s).all()
            guess=np.argsort(-s,axis=1,kind='stable')[:,:10]
            vals=np.take_along_axis(s,guess,1)
            data[k]=np.where(vals<=-1e5,-1,pool[guess])
        save(name,pool=pool,size=linked.sum(1),**data)
        return list(mode)
    uids=np.arange(len(obj))^1
    methods=run_set(large,'large')
    record('contract',dict(methods=methods,large=len(large),object_exclusion=len(held),
        source_count=len(set(src)),focus='sense_joint',cooccurrence_count=int(c.sum())))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
