"""V1390. Recover missing coordination membership using the previous training-only fuzzy pool."""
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
    assert free>105*2**30+5*2**20,('disk',free)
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
from collections import Counter
from components_ed_v1096 import unit
from pool_ed_v1139 import family
z=dict(load(1113,'train'));B=load(1113,'bank')['B']
y=load(1144,'train')['target'];rel=read(1144,'classes')['rel']
s=read(1093,'train_words');g=read(1094,'grammar')
lex=np.array([w.lower()for row in s for w in row])
idx=np.flatnonzero(y[:,3]==rel.index('cc'))
counts=Counter(lex[idx]);names=sorted(str(k) for k,v in counts.items()if v>=100 and k.isalpha())
u=idx[np.isin(lex[idx],names)]
P=unit(np.einsum('ij,ijk->ik',z['pw'][u].astype('f'),B[z['p'][u]]))
tick()
from coord_ed_v1390 import backup
missing=~P.any(1)
P=backup(P,u,s,z['g'],g,load,read,guard)
D=unit(np.stack([P[lex[u]==k].mean(0)for k in names]))
top=P@D.T
valid=(np.array(names)[top.argmax(1)]==lex[u])&(top.max(1)>.99)
assert (np.linalg.norm(D,axis=1)>.99).all()
tick(2);save('basis',basis=D);record('list',dict(names=names,rows=len(u),missing=int(missing.sum()),tested=int(valid.sum())))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
