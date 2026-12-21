"""V1870. Row-independent numeric contraction across each complete panel. No labels"""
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
    assert free>82*2**30+512*2**20+36*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==100 and plan['solve_cap']==0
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
from form_ed_v1831 import allowed,embed,sequences,decode
e=dict(load(1831,'encoder'));d=dict(load(1831,'decoder'))
def stable(x):
    # Row-independent accumulation in double precision. No fitted parameter changes.
    u=embed(sequences(x),e['code']).astype('d').reshape(len(x),192)
    H=np.einsum('ij,jk->ik',u,e['mix'].astype('d'),optimize=False)
    H/=np.sqrt(np.sum(H*H,axis=1,keepdims=True))
    return H.astype('f2')
v=set(read(1096,'roots'))
def examine(s,j):
    w=[u.lower()for l in read(s,'source')['sentences']for u in l]
    old=load(j,'words'+str(s))['form']
    i=np.array([k for k,x in enumerate(w)if allowed(x) and x not in v])
    assert np.array_equal(i,np.flatnonzero(old.any(1)))
    y=[w[k]for k in i]
    X=np.zeros_like(old)
    for k in range(0,len(i),256):
        tick()
        X[i[k:k+256]]=stable(y[k:k+256])
    assert np.array_equal(X[i],stable(y[::-1])[::-1])
    assert decode(X[i].astype('f'),d)==y
    assert len(set(u.tobytes()for u in X[i]))==len(set(y))
    save('words'+str(s),form=X,o=load(j,'words'+str(s))['o'])
    return dict(types=len(set(y)),n=len(y),extra=len(set(u.tobytes()for u in old[i]))-len(set(y)),
                diff=int((X!=old).any(1).sum()),maxdiff=float(abs(X-old).max()))
record('checks',{str(s):examine(s,j)for s,j in [(1813,1832),(1827,1832),(1842,1843),(1853,1854),(1860,1861)]})
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
