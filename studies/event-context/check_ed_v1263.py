"""V1263. Evaluate fixed residual and control against all 1662 labels, unlabeled partition 0."""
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
    assert free>108*2**30+3*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==51 and plan['solve_cap']==0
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
from change_ed_v1263 import Change
from edges_ed_v1254 import detect
def run():
    model=Change(load)
    X=load(1107,'dev')['X']
    assert X.shape==(153559,594)
    z=load(1100,'dev');e=np.r_[np.unpackbits(load(1254,'edges')['bits']).astype(bool),True]
    t=detect(z['p'],z['pw'],e,guard)
    lo,hi=[0,51200,102400,153559][0:0+2]
    def evaluate(q,u):
        tick()
        m=model.scores(q,u,guard)
        assert all(np.isfinite(v).all() for v in m.values())
        return {k:v.argmax(1).astype('i2')for k,v in m.items()}
    preds={}
    for j in range(lo,hi,1024):
        guard();sl=slice(j,min(j+1024,hi))
        for k,v in evaluate(X[sl],t[sl]).items():
            if k not in preds:preds[k]=np.empty(hi-lo,'i2')
            preds[k][j-lo:j-lo+len(v)]=v
    sl=slice(lo+3072,lo+3328)
    for k,v in evaluate(X[sl],t[sl]).items():assert np.array_equal(v,preds[k][3072:3328])
    save('pred',**preds)
    record('counts',dict(start=lo,end=hi,rows=hi-lo,classes=1662))
run()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
