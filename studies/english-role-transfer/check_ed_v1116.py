"""V1116. Role inference on all 2001 EWT development sentences, no text or labels. Two state reads, six arms and one prefix replay."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==9 and plan['solve_cap']==0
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
z=dict(load(1113,'dev'));B=load(1113,'bank')['B']
w=dict(load(1115,'event'));t=states(z,B,guard)
# Produce candidate-independent unlabelled site values. The decoder will never receive indices or raw text.
L=language(t)
assert L.shape==(25147,337)
save('positions',X=L)
meta={};summary={}
for arm in ['sym','grammar','signed','flip','no_p','no_c']:
    guard()
    u=t.copy()
    if arm=='no_p':u['P']=np.zeros_like(u['P'])
    if arm=='no_c':u['C']=np.zeros_like(u['C'])
    ix,h=predict(u,w,arm if arm in ['sym','grammar']else 'signed',guard,flip=arm=='flip')
    assert np.isfinite(h).all()and len(ix)>0
    assert (t['s'][ix[:,1:]]==ix[:,:1]).all()
    meta[arm]=ix;summary[arm]=len(ix)
    if arm in ['signed','grammar','sym','flip']:
        save(arm,X=L[ix[:,1:]])
# Repeat a complete prefix separated exactly on a sentence boundary.
end=256;b=z['o'][end]
sub={k:(v[:end+1]if k=='o'else v[:b])for k,v in z.items()}
t2=states(sub,B,guard)
other,_=predict(t2,w,'signed',guard)
q=meta['signed']
assert np.array_equal(q[q[:,0]<end],other)
assert np.array_equal(L[:b],language(t2))
save('index',**meta)
record('scope',summary)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=9,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
