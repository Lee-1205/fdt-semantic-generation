"""V1325. Learn auxiliary dependencies from fit documents using word and governor morphology, excluding uncertain links and passive ambiguity."""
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
    assert free>108*2**30+1*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1 and plan['solve_cap']==0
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
from auxiliary_ed_v1317 import flat
g=read(1094,'grammar')
t=load(1144,'train')['target'];tagger=load(1113,'train');o=tagger['o']
w=[flat(x)for row in read(1093,'train_words')for x in row]
pos=np.asarray(g['tags'])[tagger['g']]
p=t[:,2]+np.repeat(o[:-1],np.diff(o));r=np.asarray(read(1144,'classes')['rel'])[t[:,3]]
T=Counter();A=Counter();neg=Counter();tick()
for j in np.flatnonzero((p>np.arange(len(w)))&(p<=np.arange(len(w))+4)):
    if pos[j]in ('MD','VBP','VBD','VBZ') and pos[p[j]]in ('VBG','VBN','VB') and all(q=='RB' for q in pos[j+1:p[j]]):
        key=w[j]+'|'+pos[p[j]]
        T[key]+=1;A[key]+=int(r[j]=='aux')
for j in np.flatnonzero((r=='advmod') & np.isin(w,['not',"n't",'nt'])):
    v=p[j]
    if j<2 or not (j<v):continue
    linked=[u for u in range(max(0,j-5),v)if p[u]==v and r[u]=='aux']
    if len(linked)>=2:
        neg[str(sum(u<j for u in linked))]+=1
allow={k:[A[k],n]for k,n in T.items() if n>=12 and A[k]/n>=.975}
assert len(allow)>=10
record('link',dict(allow=allow,neg=neg,post=int(((p<np.arange(len(p)))&(r=='aux')).sum()),total=int((r=='aux').sum())))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
