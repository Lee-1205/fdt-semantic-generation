"""V1012. Source-only carrier transfer on all natural sites. Separate the observed adaptation and test. No scores."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from carrier_ed_v1008 import xfer
A=Path('research/artifacts')
b=np.load(A/'ed_v1008_dec17/basis.npz')
graph,usage=b['graph'],b['usage']
# Use the model without authored lessons on the input side; the decoder's fixed bank reflects its training.
q=np.load(A/'ed_v945_dec17/predictions.npz')
ptr,h=q['ptr'],q['address']
ix=np.flatnonzero(np.diff(ptr)>0)
assert len(ix)==79777
u=np.load(A/'ed_v999_dec17/corpus.npz')
count=np.load(A/'ed_v998_dec17/memory2489.npz')['count8']
prob=u['2489_fit0']
a=xfer(graph,usage,h,ptr,prob,guard)[ix]
own=np.repeat(np.arange(len(ptr)-1),np.diff(ptr))
def weight(p,own,h,idx):
    return np.bincount(own,weights=p*(count[h]>=5),minlength=max(idx)+1)[idx].astype('f')
w=weight(prob,own,h,ix)
assert w.min()>=0 and w.max()<=1.000001
x=np.load(A/'ed_v900_dec17/split.npz')
ids=x['ids'][x['offsets'][32229]:][ix]
groups=np.argsort(ids,kind='stable')
# Shuffle packets among same spellings only, no labels or sense-based selection.
offset=np.r_[0,np.flatnonzero(np.diff(ids[groups]))+1,len(ix)]
dest=np.arange(len(ix))
for j,k in zip(offset,offset[1:]):
    if k-j>1:
        block=groups[j:k]
        dest[block]=np.roll(block,-1)
assert np.array_equal(ids,ids[dest]) and len(set(dest))==len(ix)
with (root/'test.npz').open('xb')as f:np.savez(f,value=a,w=w)
with (root/'control.npz').open('xb')as f:np.savez(f,ix=ix,dest=dest)
for label,n in [('test',994),('fresh',1003)]:
    t=np.load(A/('ed_v%d_dec17/scoped.npz'%n))
    idx=np.arange(len(t['x']))
    own=np.repeat(idx,np.diff(t['ptr']))
    prob=np.load(A/('ed_v1006_dec17/'+label+'.npz'))['normal']
    out=weight(prob,own,t['key'],idx)
    with (root/(label+'_gate.npy')).open('xb')as f:np.save(f,out)
with (root/'gate.npy').open('xb')as f:np.save(f,(count>=5).astype('f'))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
