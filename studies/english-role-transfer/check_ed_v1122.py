"""V1122. Frozen event selection for additional transfer panel, all sites. Six approaches and one repeat, one state computation."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==0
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

from event_ed_v1115 import states,predict,language
z=dict(load(1121,'held'));B=load(1113,'bank')['B']
W=dict(load(1115,'event'));t=states(z,B,guard)
L=language(t);save('positions',X=L)
out={}
for k in ['grammar','sym','signed','flip','no_c','no_p']:
    u=t.copy()
    if k=='no_c':u['C']=np.zeros_like(t['C'])
    if k=='no_p':u['P']=np.zeros_like(t['P'])
    q,h=predict(u,W,k if k in ['grammar','sym']else 'signed',guard,k=='flip')
    assert (t['s'][q[:,1:]]==q[:,:1]).all() and np.isfinite(h).all()
    out[k]=q
    if k=='signed':save('signed',X=L[q[:,1:]])
assert np.array_equal(predict(t,W,'signed',guard)[0],out['signed'])
save('index',**out)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=8,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
