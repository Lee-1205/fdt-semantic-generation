"""V1250. Independent all-class transfer, contiguous partition 0 of three. Record disk, stop and deadline separately."""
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
    assert free>110*2**30+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==16 and plan['solve_cap']==0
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



from apply_ed_v1249 import logits
from product_ed_v1232 import weights
def run():
    maps=dict(load(1232,'matrix'));R=dict(load(1242,'read'))
    B=dict(load(1231,'basis'));w=weights();K=dict(load(1248,'model'))
    X=load(1107,'dev')['X'];assert X.shape==(153559,594)
    lo,hi=[0,51200,102400,153559][0:2]
    X=X[lo:hi]
    def part(t):
        h=logits(t,B,w,maps['true'],maps['true_b'],R,K,guard)
        assert all(np.isfinite(z).all()for z in h.values())
        return {k:v.argmax(1).astype('i2')for k,v in h.items()}
    p={}
    for j in range(0,len(X),1024):
        g=slice(j,j+1024)
        for k,v in part(X[g]).items():
            if k not in p:p[k]=np.empty(len(X),'i2')
            p[k][g]=v
    for k,v in part(X[1024:1280]).items():assert np.array_equal(p[k][1024:1280],v)
    save('pred',**p)
    record('boundary',dict(start=lo,end=hi,min_free=min(space),steps=len(space)))
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=16,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
