"""V1109. Unlabeled all-site English prediction using three arms and one signed-context flip. Four stream passes plus one repeat slice."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==5 and plan['solve_cap']==0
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

X=load(1107,'dev')['X']
W=dict(load(1108,'weights'))
assert X.shape==(153559,594)and set(W)=={'both','pair','signed','both_b','pair_b','signed_b'}
# No output vocabulary, target positions, references, or example index are loaded.
def classify(q,k,flip=False):
    u=q[:,:len(W[k])]
    if flip:
        u=u.copy();u[:,393:]*=-1
    r=u@W[k]+W[k+'_b']
    assert np.isfinite(r).all()
    return r.argmax(1).astype('i2')
out={}
for key in ('signed','pair','both','both_flip'):
    guard()
    pred=[]
    for i in range(0,len(X),1024):
        guard()
        pred.append(classify(X[i:i+1024],key.split('_')[0],key.endswith('flip')))
    out[key]=np.concatenate(pred)
assert np.array_equal(out['both'][:1024],classify(X[:1024],'both'))
save('pred',**out)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=5,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
