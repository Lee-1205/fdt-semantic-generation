"""V1374. Estimate marker frequency for local syntactic configurations with four document groups. No hand-labeled anchors."""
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
    assert free>105*2**30+1*2**20,('disk',free)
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
from local_ed_v1374 import frame
from connective_ed_v1369 import route
fit=dict(load(1369,'detector'));g=read(1094,'grammar');cl=read(1144,'classes')
q=dict(load(1113,'train'));t=load(1144,'train')['target']
tick();ix,z,P=route(q,load(1113,'bank')['B'],fit,g['tags'],guard)
s=np.repeat(np.arange(len(q['o'])-1),np.diff(q['o']))
rel=np.array(cl['rel'])[t[:,3]];p=np.array(cl['pos'])[t[:,4]]
head=t[:,2]+q['o'][s]
target=(rel=='mark')&(p=='SCONJ')&(rel[head]=='advcl')&(t[:,2]>=0)
agree=frame(ix,q['g'],q['o'],g['tags'])
assert len(ix)==2492 and agree.sum()==601
groups=[]
# Estimate by document groups: a frame must exceed 70% positives in every training block.
docs=np.array(read(1093,'train_docs'))[s[ix]]
fold=np.array([int(hashlib.sha256(v.encode()).hexdigest(),16)%4 for v in docs])
for k in range(4):
    u=ix[agree&(fold==k)];groups.append([int(target[u].sum()),len(u)])
hit=int(target[ix[agree]].sum());n=int(agree.sum())
floor=float(np.log((hit+1)/(n-hit+1)))if min(a/b for a,b in groups)>.70 else -10.
y=(z>0)|(agree&(floor>0))
record('gate',dict(count=n,correct=hit,groups=groups,floor=floor,tp=int(target[ix[y]].sum()),pred=int(y.sum())))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
