"""V1356. Build fuzzy-only context at fixed training sites. Check unchanged 594 local coordinates and document isolation."""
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
    assert free>105*2**30+208*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==0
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
from radius_ed_v1356 import extract
t=load(1354,'objective');target=load(1101,'targets')['at']
sites=t['site'];B=load(1113,'bank')['B']
all_sites,lookup=np.unique(np.r_[sites,target],return_inverse=True)
meta=load(1354,'boundaries');o=meta['o'];doc=meta['doc']
z=dict(load(1100,'fit'));tick()
X=extract(z,B,o,doc,all_sites,guard)
a,b=np.split(lookup,[len(sites)])
assert np.array_equal(all_sites[a],sites)and np.array_equal(all_sites[b],target)
assert np.isfinite(X).all()and X.shape==(len(all_sites),786)
tick()
assert np.array_equal(load(1107,'fit')['X'],X[b,:594])
# Isolate an entire interior document. The left edge must discard previous context.
s=np.flatnonzero(doc==np.unique(doc)[28])
l,r=s[0],s[-1]+1
k=np.flatnonzero((all_sites>=o[l])&(all_sites<o[r]))
assert len(k)>0
tick()
Y=extract({key:v[o[l]:o[r]]for key,v in z.items()},B,o[l:r+1]-o[l],doc[l:r],all_sites[k]-o[l],guard)
assert np.allclose(X[k],Y,rtol=0,atol=2.e-6)
# No earlier sentence can affect the previous-context channel of document-initial sentences.
first=np.r_[True,np.diff(doc)!=0]
st=first[np.searchsorted(o,all_sites,side='right')-1]
assert not X[st,690:].any()
# Candidate targets matched in every anchor and form coordinate.
for col in [1,2]:
    i=t['trip'][:,0];j=t['trip'][:,col]
    assert np.array_equal(X[a[i],:201],X[a[j],:201])
save('encoded',X=X,a=a,b=b)
record('fit',dict(n=len(X),audit_doc=len(k),first=int(st.sum()),far=int(np.any(X[:,594:690]!=0,axis=1).sum()),prior_sent=int(np.any(X[:,690:]!=0,axis=1).sum())))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
