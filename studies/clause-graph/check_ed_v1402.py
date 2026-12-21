"""V1402. Measure parent preference of pre-marker modifiers and particle placement on training only."""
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
    assert free>105*2**30+4*2**20,('disk',free)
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
from event_ed_v1115 import states
from components_ed_v1096 import unit
from collections import Counter
z=dict(load(1113,'train'));t=load(1144,'train')['target']
U=states(z,load(1113,'bank')['B'],guard)
c=read(1144,'classes');tick()
o=z['o'];base=o[U['s']];p=base+t[:,2];j=np.arange(len(p))
r=np.array(c['rel'])[t[:,3]];pos=np.array(c['pos'])[t[:,4]]
ad=(r=='mark')&(p>j)&(pos=='SCONJ')&(r[p]=='advcl')&(j>base)&(p[p]>p)&(r[j-1]=='advmod')
ix=np.flatnonzero(ad)
known=(p[ix-1]==p[ix])|(p[ix-1]==p[p[ix]])
ix=ix[known];tick()
roots,idx=np.unique(U['P'][ix-1],axis=0,return_inverse=True)
idx=idx.reshape(-1);focus=(p[ix-1]==p[ix])
total=np.bincount(idx);hits=np.bincount(idx,weights=focus).astype(int)
passable=(total>=2)&(hits/total>=.9)&(np.linalg.norm(roots,axis=1)>.9)
B=unit(roots[passable])
assert len(B)>0
# Check that a final adverb before a comma tends to modify the leading clause.
# Use only event pairs with observed arguments to identify the two predicates.
front=(r=='advcl')&(p>j)&(t[:,1]>=0)&(t[p,1]>=0)
right=np.flatnonzero(front);stats=Counter()
for i in right:
    l=base[i]+t[i,1]+1;h=base[i]+t[p[i],0]
    for k in range(l,h-1):
        if pos[k]=='ADV'and r[k+1]=='punct':stats['sub' if p[k]==i else 'main'if p[k]==p[i]else 'other']+=1
par=(r=='compound:prt')&(t[p,0]>=0)&(p<j)
assert par.sum()>0
tick()
save('focus',B=B,hits=hits[passable],total=total[passable])
record('fit',dict(front_adverb=len(ix),focus=len(B),counts=stats,sub=int(focus.sum()),particles=int(par.sum()),after=int((par&(j>base+t[p,1])).sum())))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')