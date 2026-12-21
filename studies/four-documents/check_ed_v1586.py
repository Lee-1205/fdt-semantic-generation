"""V1586. Full stream blind read with frozen two-by-two maps. No targets or grouping."""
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>102*2**30+512*2**20+64*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==80 and plan['solve_cap']==0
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
def pack_numeric(name,**kw):
    guard()
    # Upper bound on the uncompressed size plus header per attribute before writing.
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + sum(v.nbytes+2048 for v in kw.values()) + 2**18 < plan['output_mib']*2**20
    with (root/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
save=pack_numeric

from separate_ed_v1585 import project,surround
from read_ed_v1102 import unit
def main():
    model=dict(load(1585,'metric'));B=load(1113,'bank')['B']
    o=load(1355,'boundaries')['o']
    z=load(1100,'dev');z={k:z[k] for k in ('p','pw')}
    # Storage selector only. All context rows and model projections are computed.
    idx=load('915b','contrasts')['index']-24348
    assert len(idx)==28375 and np.all(np.diff(idx)>0)
    X=load(1107,'dev')['X']
    assert X.shape==(153559,594)and len(X)==o[-1]
    out={};checked=0
    for j in range(0,len(X),2048):
        tick()
        u=np.arange(j,min(len(X),j+2048))
        v=surround(z,o,u,B,guard)
        q=project(X[u],v,model)
        q['neighbor']=unit(v)
        q['sum']=unit(v[:,:96]+v[:,96:])
        q['signed']=X[u,393:489]
        q['morph']=X[u,585:594]
        q['mix']=unit(X[u,201:594])
        ix=np.flatnonzero((idx>=j)&(idx<j+len(u)));checked+=len(ix)
        for k,r in q.items():
            assert np.isfinite(r).all()
            if j==0:out[k]=np.empty((len(idx),r.shape[1]),'f2')
            out[k][ix]=r[idx[ix]-j]
    assert checked==len(idx)
    # One sentence versus stream, and mirror left/right with no cross-boundary carry.
    sl=np.argmax(np.diff(o));a,b=o[sl:sl+2]
    vec=surround(z,o,np.arange(a,b),B,guard)
    for flip in [False,True]:
        part={k:x[a:b][::-1 if flip else 1] for k,x in z.items()}
        y=surround(part,np.array([0,b-a]),np.arange(b-a),B,guard)
        if flip:y=np.column_stack((y[::-1,96:],y[::-1,:96]))
        assert np.array_equal(vec,y)
    save('pred',pos=idx,**out)
    record('checks',dict(rows=len(X),saved=len(idx),sentence=int(b-a),mirror=True))
main()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
