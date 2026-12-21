"""V1743. Strong joint score requirement and second mixture draw"""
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
    assert free>82*2**30+512*2**20+10*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==592 and plan['solve_cap']==0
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
m=load(1096,'model');R=load(1222,'map')['R']
B=m['vec'];L=m['lex'];H=load(1528,'vectors')['residual']
def top(X,W):
    ix=[];sc=[]
    for k in range(0,len(X),192):
        tick()
        y=X[k:k+192]@W.T
        win=y.argmax(1);t=np.arange(len(y));a=y[t,win];y[t,win]=-2
        ix.append(win);sc.append(np.stack([a,a-y.max(1)],1))
    return np.concatenate(ix),np.concatenate(sc)
def test(H):
    i,u=top(unit(H@R),L);j,v=top(H,B)
    agree=(i==j)&(u[:,0]>.70)&(v[:,0]>.70)
    prev=((u[:,0]>.70)&(u[:,1]>.02))|(agree&(v[:,1]>.02))
    joint=prev|(agree&(u[:,0]>.85)&(v[:,0]>.85)&(u[:,1]>.005)&(v[:,1]>.005)&(u[:,1]+v[:,1]>.02))
    return np.stack([np.where(rule,i,-1)for rule in (prev,joint)]),np.stack([u,v])
rng=np.random.default_rng(1742)
x,y=test(H)
noise=unit(rng.standard_normal(H.shape,dtype='f'))
a,b=test(unit(H+.2*noise))
# Negative control: an equally weighted mixture is deliberately ambiguous.
p=rng.permutation(len(H));f,g=test(unit(H+H[p]))
assert (p!=np.arange(len(p))).all()
h=rng.permutation(len(H));keep=h!=np.arange(len(h))
other,_=test(unit(H+H[h]))
save('gates',clean=x,score=y,noise=a,blended=f,partner=p,additional=other,included=keep)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
