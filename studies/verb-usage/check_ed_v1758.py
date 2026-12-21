"""V1758. Induce sense directions with and without cross-predicate support and a controlled within-form null"""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==5 and plan['solve_cap']==0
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
from usage_ed_v1754 import view,slices,unit
def learn():
    t=dict(load(1752,'observations'));z=dict(load(1757,'gloss'))
    f=load(1752,'scoring')
    h=f['h'];r=f['f']
    y=load(1752,'answers')['goal']
    m=len(y)
    X=np.concatenate([t['X'],z['X']]).astype('f')
    rows=np.column_stack([np.r_[r[y],z['f']],np.r_[h[y],z['h']]])
    pairs,j=np.unique(rows,axis=0,return_inverse=True);j=j.flatten()
    ids,group,count=np.unique(pairs[:,0],return_inverse=True,return_counts=True)
    group=group.ravel();o=np.r_[0,count.cumsum()]
    assert np.array_equal(pairs[j],rows)
    # Independent statistical priors for natural and dictionary contexts.
    U=len(pairs);cn=np.bincount(j[:m],minlength=U);cg=np.bincount(j[m:],minlength=U)
    c=cn+cg
    M=load(1528,'vectors')
    mu=np.stack([X[:m].mean(0),X[m:].mean(0)])
    def centroid(A):
        s=np.zeros((U,A.shape[1]),'f');p=np.zeros_like(s)
        np.add.at(s,j[:m],A[:m]);np.add.at(p,j[m:],A[m:]);tick()
        return s,p
    A=np.vstack([view(X[:m],mu[0],'joint'),view(X[m:],mu[1],'joint')])
    s,p=centroid(A)
    # Borrow evidence from other verbs sharing an annotation. Retain an unshared arm.
    _,sense=np.unique(pairs[:,1],return_inverse=True);sense=sense.ravel()
    H=np.zeros((sense.max()+1,A.shape[1]),'f')
    np.add.at(H,sense,s+p);others=H[sense]-s-p
    coeff=.5*np.minimum(np.sqrt(c),4)[:,None]
    cross=unit((s+p+unit(others)*coeff).astype('f'))
    # Same training contexts but permute associations within the predicted root/form block.
    rng=np.random.default_rng(1758)
    tag=X[:,288:298].argmax(1)
    ix=np.arange(len(j))
    for u in slices(group[j]):
        key=tag[u]+10*(u>=m)
        for k in np.unique(key):
            w=u[key==k];ix[w]=rng.permutation(w)
    assert np.all(group[j]==group[j[ix]]) and np.all(tag==tag[ix])
    left,right=centroid(A[ix])
    counts=np.stack([cn,cg],1)
    # Train-only numerical directions. Dev never receives labels or sense names.
    save('bank',p=M['membership'][ids],pw=M['weight'][ids],o=o,counts=counts,mu=mu,
        natural=unit(s),gloss=unit(p),combined=unit(s+p),cross=cross,shuffled=unit(left+right),
        cue=unit((s+p)[:,:96]),no_c=unit((s+p)[:,96:]),form=unit((s+p)[:,288:]))
    save('scoring',f=pairs[:,0],h=pairs[:,1])
    record('protocol',dict(types=len(ids),readings=U,natural=int(cn.sum()),gloss=int(cg.sum()),shared=int(((cn>0)&(cg>0)).sum()),
        rows_permuted=int((j[ix]!=j).sum()),linked=int((np.linalg.norm(others,axis=1)>1.e-4).sum())))
learn()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
