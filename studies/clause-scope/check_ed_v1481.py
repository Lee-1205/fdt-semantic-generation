"""V1481. Estimate recipient-theme licensing and theme support from EWT train dependency statistics."""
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
    assert free>105*2**30+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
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
from residual_ed_v1165 import project
t=load(1144,'train')['target'];o=load(1113,'train')['o'];s=np.repeat(np.arange(len(o)-1),np.diff(o))
R=np.asarray(read(1144,'classes')['rel'])[t[:,3]];h=o[s]+t[:,2];I=np.arange(len(t))
lem=np.asarray([p[0].lower()for b in read(1093,'train_tags')for p in b])
assert len(lem)==len(I)
take=np.flatnonzero((R=='iobj')&(h<I)&(h>=o[s])&(t[h,1]+o[s]>I)&(t[h,0]>=0))
strong=Counter(lem[h[take]]);roles=Counter(lem[R=='obj']);oblique=Counter(lem[np.isin(R,['obl:unmarked','obl'])])
numbered=Counter(lem[h[(R=='nummod')&(h>I)]])
index={v:i for i,v in enumerate(read(1096,'roots'))}
stems=sorted(v for v,n in strong.items()if n>=2 and v in index)
c=dict(load(1165,'codes'));B=load(1113,'bank')['B']
tick()
def project_list(seq):
    ix=np.array([index[v]for v in seq])
    return project(c['address'][ix],c['mass'][ix],B,guard)
# Evidence of ordinary direct object use, guarded against duration-like obliques.
items=sorted(v for v,n in roles.items() if n>=2 and v in index and not(numbered[v]>=5 and oblique[v]>2*n))
save('evidence',verbs=project_list(stems),themes=project_list(items))
record('report',dict(cooccurrences=len(take),heads=len(strong),supported=len(stems),themes=len(items),support=sorted(strong.values(),reverse=True)))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
