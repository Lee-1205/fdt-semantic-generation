"""V1835. Learn contextual proper-noun evidence from EWT TRAIN only, mask center"""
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
    assert free>82*2**30+512*2**20+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==65 and plan['solve_cap']==5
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
from event_ed_v1115 import states
from nominal_ed_v1835 import features
from form_ed_v1831 import allowed
t=dict(load(1113,'train'));vocab=set(read(1096,'roots'))
X=[w.lower() for line in read(1093,'train_words')for w in line]
gold=np.asarray([p.startswith('NNP')for line in read(1093,'train_tags')for _,p in line])
ix=np.flatnonzero(np.array([allowed(w) and w not in vocab for w in X])&~t['pw'].any(1))
assert len(ix)==8937 and gold[ix].sum()==3924
z=states(t,load(1113,'bank')['B'],guard)
z['g']=t['g']
tick()
Y=gold[ix].astype('f')
A=features(z,ix)
W=[]
for name,k in [('all',{}),('grammar',dict(no_p=True,no_c=True)),('memory',dict(no_g=True)),('prior',dict(no_g=True,no_c=True)),('context',dict(no_g=True,no_p=True))]:
    tick(solve=1)
    F=features(z,ix,**k)
    G=F.T@F+8*np.eye(F.shape[1]);G[0,0]-=8
    W.append(np.linalg.solve(G,F.T@Y).astype('f'))
save('weights',W=np.stack(W,1))
record('training',dict(n=len(ix),proper=int(Y.sum()),features=A.shape[1],ridge=8,cut=.5,
    arms=['neighbor POS with prior and context','neighbor POS','both fuzzy','prior only','context only']))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
