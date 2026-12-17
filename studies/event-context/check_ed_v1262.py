"""V1262. Fit within-group changes for same and different target pairs. Freeze all fuzzy inputs. TRAIN only."""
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
    assert free>108*2**30+15*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==5 and plan['solve_cap']==3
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
from product_ed_v1232 import features,weights
def fit():
    X=load(1107,'fit')['X']
    src=load(1101,'targets')
    y=src['y']
    q=dict(load(1231,'basis'))
    assert X.shape==(48797,594) and np.isfinite(X).all()
    # Features are numerical. Only training has group labels or output targets.
    tick()
    Z=features(X,q,'true',weights())
    assert np.allclose(Z[:150],features(X[:150],q,'true',weights()),atol=1.e-5);tick()
    P=Z[:,:201].astype('d');C=Z[:,201:].astype('d');del Z
    _,g,n=np.unique(P,axis=0,return_inverse=True,return_counts=True)
    g=g.ravel()
    assert len(n)==7966 and len(np.unique(P[:,9:],axis=0))==3558
    # Linear conditional expectation of context with its constant carried by the 9 one-hot columns.
    assert np.all(P[:,:9].sum(1)==1)
    tick(solve=1)
    A=P.T@P+np.eye(201)*3
    rhs=P.T@C;M=np.linalg.solve(A,rhs)
    assert np.linalg.norm(A@M-rhs)/np.linalg.norm(rhs)<1.e-9
    # (1/n) sum_{i<j in group} (c_i-c_j)(c_i-c_j)^T = sum_i centered(c_i) centered(c_i)^T.
    # Thus identical-target pairs penalize drift and different-target pairs teach contrasts.
    S=np.zeros((len(n),905),'d')
    for a in range(0,len(C),4096):
        guard();sl=slice(a,a+4096)
        np.add.at(S,g[sl],C[sl])
    S/=n[:,None]
    for a in range(0,len(C),2048):
        sl=slice(a,a+2048);C[sl]-=S[g[sl]]
    guard()
    cnt=np.unique(np.stack([g,y],1),axis=0,return_counts=True)[1]
    ns=int(cnt@(cnt-1)//2);nd=int(n@(n-1)//2)-ns
    assert nd==400089 and ns>0
    normal=C.T@C
    normal.flat[::906]+=3
    assert np.isfinite(normal).all()
    cut=np.flatnonzero((g<1500)&(n[g]>=2)&(n[g]<=10))
    i,j=np.where(np.triu(g[cut,None]==g[cut],1))
    i,j=cut[i],cut[j]
    # Verify Y as well as the normal matrix by direct pair differences.
    c=C[:,:24]
    d=c[i]-c[j];u=d/n[g[i],None]
    assert np.allclose(d.T@u,c[cut].T@c[cut],atol=1.e-9)
    a=np.zeros((1662,24));b=a.copy()
    np.add.at(a,y[i],u);np.add.at(a,y[j],-u)
    np.add.at(b,y[cut],c[cut])
    assert np.allclose(a,b,atol=1.e-9)
    rng=np.random.default_rng(1262);idx=np.lexsort((rng.random(len(y)),g));start=np.r_[0,n.cumsum()[:-1]]
    p=np.empty_like(idx);p[idx]=np.roll(idx,1);p[idx[start]]=idx[n.cumsum()-1]
    assert np.array_equal(g[p],g)and np.array_equal(np.sort(p),np.arange(len(g)))
    out=dict(center=M.astype('f'))
    stat=dict(places=len(y),groups=len(n),singletons=int((n==1).sum()),same=ns,different=nd,
       brute=len(i),brute_same=int((y[i]==y[j]).sum()),rotated=int((y[p]!=y).sum()),variants={})
    for key,v in (('contrast',y),('control',y[p])):
        tick(solve=1)
        T=np.zeros((1662,905),'d')
        for a in range(0,len(C),4096):
            guard();sl=slice(a,a+4096);np.add.at(T,v[sl],C[sl])
        W=np.linalg.solve(normal,T.T)
        err=np.linalg.norm(normal@W-T.T)/np.linalg.norm(T)
        assert err<1.e-9 and np.max(np.abs(W.sum(1)))<1.e-7
        out[key]=W.astype('f')
        stat['variants'][key]=dict(relative_error=float(err),norm=float(np.linalg.norm(W)))
    save('change',**out);record('fit',stat)
fit()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
