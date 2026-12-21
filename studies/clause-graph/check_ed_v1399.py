"""V1399. Learn directed attachment between adjacent events in both orders on training documents only."""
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
    assert free>105*2**30+8*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==11 and plan['solve_cap']==9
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
from pair_ed_v1399 import propose,fit
from components_ed_v1096 import unit
from event_ed_v1115 import states
from collections import Counter
tick()
z=dict(load(1113,'train'));t=load(1144,'train')['target']
U=states(z,load(1113,'bank')['B'],guard);s=U['s'];o=z['o'];off=o[s]
c=read(1144,'classes');pos=np.array(c['pos'])[t[:,4]];rel=np.array(c['rel'])[t[:,3]]
v=np.flatnonzero((t[:,0]>=0)&(t[:,1]>=0))
h=np.column_stack([s[v],off[v]+t[v,0],v,off[v]+t[v,1]])
p=off+t[:,2]
valid=(rel=='mark')&(p>=off)&(pos=='SCONJ')&(rel[p]=='advcl')&(p[p]>=off)
labels=np.array([x.lower()for row in read(1093,'train_words')for x in row])
ok=valid&np.isin(p,v)&np.isin(p[p],v)
freq=Counter(labels[ok])
words=sorted(str(w)for w,f in freq.items()if f>=2 and w.isalpha())
basis=unit(np.stack([U['P'][valid&(labels==w)].mean(0)for w in words]))
mask=np.linalg.norm(basis,axis=1)>.99
words=[w for w,vv in zip(words,mask)if vv];basis=basis[mask]
tick()
rows,F,front=propose(U,h,basis,guard)
l,r,j=rows.T
y=ok[j]&(p[j]==np.where(front,v[l],v[r]))&(p[p[j]]==np.where(front,v[r],v[l]))
assert np.all(np.array(words)[(U['P'][j]@basis.T).argmax(1)]==labels[j])
w,hist=fit(F,y,guard,tick)
save('model',w=w,basis=basis)
record('fit',dict(rows=len(j),features=F.shape[1],twin=int(ok.sum()),events=len(v),positive=int(y.sum()),pred=int((F@w>0).sum()),tp=int((y&(F@w>0)).sum()),front=int((y&front).sum()),loss=hist))
record('words',words)

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
