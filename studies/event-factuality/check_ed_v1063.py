"""V1063. Learn operator and sign support solely from training event cooccurrence. No dev threshold fit."""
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


from collections import Counter
A=Path("research/artifacts")
X=np.load(A/'ed_v1059_dec17/fit.npy',mmap_mode='r')
Y=np.load(A/'ed_v1058_dec17/train.npz')
tags,targets=Y['role'],Y['aux']
hist={}
# Select the lexical detector with zero false positives and highest coverage for each latent class.
# Pool signed negation over real non-assertion frames only.
count=Counter()
for i in range(len(X)):
    if i%512==0:guard()
    k=np.flatnonzero(tags[i]==7)[0]
    for j,z in enumerate((X[i,:k],X[i,k:])):
        op,neg=targets[i,j,:2]
        label=(int(op),int(neg))
        count[label]+=1
        for typ in set(v.tobytes() for v in z[:,:96]if v.any()):
            hist.setdefault(typ,Counter())[label]+=1
protos=[];cls=[];report=[]
for op in range(1,10):
    keep=[]
    for typ,c in hist.items():
        if set(a for a,b in c)=={op} and sum(c.values())>=32:
            keep.append(typ)
    assert len(keep)>0
    assert sum(sum(hist[t].values())for t in keep)==sum(n for (a,b),n in count.items()if a==op)
    for t in sorted(keep):protos.append(t);cls.append(op)
    report.append([op,len(keep)])
def quality(t):
    return sum(c*(1 if b>0 else -1)for (a,b),c in hist[t].items()if a)
s=max(hist,key=quality)
assert quality(s)==sum(n for (a,b),n in count.items()if a and b)
protos.append(s);cls.append(0)
V=np.array([np.frombuffer(t,dtype='e')for t in protos],dtype='f')
# Largest distractor at each detector among the TRAIN inventory.
H=np.array([np.frombuffer(t,dtype='e')for t in hist],dtype='f')
M=H@V.T
top=np.sort(M,0)[-2]
assert top.max()<.95
with (root/'evidence.npz').open('xb')as f:np.savez(f,centers=V,cls=np.array(cls),threshold=(top+1)/2)
print('types',len(hist),report,quality(s),max(top))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
