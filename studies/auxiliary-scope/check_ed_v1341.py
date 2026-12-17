"""V1341. Intervene on prior fuzzy values only, holding grammar and all other outputs fixed. Exchange compatible argument slots and exchange numeric centroid. Erase as a second control."""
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
    assert free>108*2**30+10*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==14 and plan['solve_cap']==0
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
from concord_ed_v1321 import read_all
from operator_ed_v1327 import attach
z=dict(load(1339,'fresh_semantic'));style=dict(load(1339,'fresh_style'))
assert not z['backup'].any()
level=load(1339,'fresh_operator')['level']
ix=z['offset'][:-1];P=z['P']
# Use grammar-compatible donors only. The role reader supplies slots 0,1,2.
assert np.array_equal(z['kind'][ix[:,None]+np.arange(3)],np.tile(np.arange(3),(len(ix),1)))
order=np.arange(len(P));T=P[:,192:].argmax(1);active=T[ix]==T[ix+2]
order[ix[active]]=ix[active]+2;order[ix[active]+2]=ix[active]
qty=np.flatnonzero(z['kind']==25)
levels=np.unique(P[qty,:192],axis=0);assert len(levels)==2
for bank in levels:
    sel=(P[qty,:192]==bank).all(1)
    order[qty[sel]]=qty[np.flatnonzero(~sel)[0]]
assert np.array_equal(T,T[order])
def test(arm,M):
    B=P.copy();B[:,:192]=M
    assert np.array_equal(B[:,192:],P[:,192:])
    out=read_all(dict(z,P=B),style,load,read,guard,tick)
    tick();record(arm,attach(z,out['plain'],level))
test('swap',P[order,:192]);save('change',donor=order)
M=P[:,:192].copy();M[order!=np.arange(len(order))]=0
test('erase',M)
record('report',dict(roles=int(active.sum()),numbers=len(qty)))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
