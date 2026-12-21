"""V1438. Train-only fuzzy marker priors for conflicting argument assignments."""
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
    assert free>105*2**30+2*2**20,('disk',free)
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
from event_ed_v1115 import states
from collections import Counter
tick()
z=dict(load(1113,'train'));tg=load(1144,'train')['target']
sentences=read(1093,'train_words')
W=[w.lower()for line in sentences for w in line]
assert np.array_equal(np.diff(z['o']),list(map(len,sentences)))
U=states(z,load(1113,'bank')['B'],guard)
R=np.asarray(read(1144,'classes')['rel'])[tg[:,3]];H=z['o'][U['s']]+tg[:,2]
tot=Counter();pos=Counter();pick={}
for i in range(1,len(W)):
    if i%8192==0:guard()
    if R[i] not in ('mark','advmod') or H[i]<=i or U['s'][i]!=U['s'][i-1] or H[H[i]]!=i-1:continue
    tot[W[i]]+=1
    if R[H[i]]=='ccomp':
        pos[W[i]]+=1
        if W[i] not in pick:pick[W[i]]=i
keep=sorted(w for w in pos if pos[w]>=4 and pos[w]*2>=tot[w])
tick()
P=U['P'][[pick[w]for w in keep]]
assert np.allclose(np.diag(P@P.T),1,atol=1e-5)
save('marks',P=P)
record('support',dict(train=len(W),markers=[[w,pos[w],tot[w]]for w in keep]))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
