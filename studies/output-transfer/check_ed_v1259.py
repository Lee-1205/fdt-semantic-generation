"""V1259. Ablate or reduce the shared offset only for nonempty unrepresented prior pairs. All sites. No labeled sites in the plan."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+4*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==11 and plan['solve_cap']==0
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



from shrink_ed_v1259 import shrink
from product_ed_v1232 import weights
from edges_ed_v1254 import detect
def run():
    W=load(1232,'matrix');R=dict(load(1242,'read'));K=dict(load(1248,'model'))
    B=dict(load(1231,'basis'));w=weights();z=load(1100,'dev')
    e=np.r_[np.unpackbits(load(1254,'edges')['bits']).astype(bool),True]
    u=detect(z['p'],z['pw'],e,guard)
    assert np.array_equal(u,load(1255,'pred')['missing'])
    ix=np.flatnonzero(u>0)
    X=load(1107,'dev')['X'];assert len(ix)==85697
    coverage=load(1255,'pred')['coverage']
    p={k:coverage.copy()for k in ('quarter','zero','base')}
    for j in range(0,len(ix),1024):
        h=ix[j:j+1024]
        t=shrink(X[h],B,w,W['true'],W['true_b'],R,K,guard)
        assert all(np.isfinite(v).all()for v in t.values())
        assert np.array_equal(t['original'].argmax(1),coverage[h])
        for k in p:p[k][h]=t[k].argmax(1)
    t=shrink(X[ix[:256]],B,w,W['true'],W['true_b'],R,K,guard)
    for k in p:assert np.array_equal(t[k].argmax(1),p[k][ix[:256]])
    save('pred',**p)
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=11,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
