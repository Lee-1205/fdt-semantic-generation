"""V1579. Project the complete unlabelled contextual stream with each historic basis, before any sense readout."""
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
    assert free>105*2**30+600*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1360 and plan['solve_cap']==0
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

from combine_ed_v1097 import packet
from read_ed_v1102 import unit
def read_context():
    d=dict(load(1096,'model'));fam=load(1100,'dev_audit')['family'];o=load(1355,'boundaries')['o']
    # All positions, no target list. Freeze input support and neighborhood.
    bases=load(1539,'replay')['D']
    assert np.array_equal(bases[-1],d['D'])
    ctx=packet(d,fam,o,guard);tick()
    assert ctx.shape==(153559,96)
    # Fix addresses for storage only. Complete stream goes through every projection.
    # Discard the original global index shift. No target, grouping or contrast labels.
    positions=load('915b','contrasts')['index']-24348
    assert len(positions)==28375 and (np.diff(positions)>0).all()
    save('raw',values=ctx[positions],pos=positions)
    for k,b in enumerate(bases):
        keys=unit(b[:,96:]);x=np.zeros_like(ctx)
        for i in range(0,len(x),1024):
            tick()
            sl=slice(i,i+1024)
            u=unit(np.maximum(unit(ctx[sl])@keys.T-.12,0))
            ix=np.argpartition(-u,23,axis=1)[:,:24];ix.sort(1)
            w=np.take_along_axis(u,ix,axis=1).astype('f2').astype('f')
            x[sl]=unit(np.einsum('ij,ijk->ik',w,keys[ix]))
        assert np.isfinite(x).all()
        if k==8:
            e=load(1107,'dev')['X'][:,201:297]
            assert np.max(abs(e-x))<1e-5
        # Store only unit-normalized 96-D channels at each original stage.
        save('stage'+str(k),values=x[positions])
read_context()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
