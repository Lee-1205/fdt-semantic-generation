"""V961. Analytical expectation of uninformative positional context under TRAIN marginals. No held features or task words."""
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


from usage_ed_v944 import V,B,unit
from evidence_ed_v943 import unpack,marginal
A=Path('research/artifacts')
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
u=np.load(A/'ed_v900_dec17/split.npz');o=u['offsets'][:28889]
x=u['ids'][:o[-1]]
prior=dict(np.load(A/'ed_v933_dec17/graph.npz'))
z=dict(np.load(A/'ed_v944_dec17/usage.npz'))
freq=np.bincount(x,minlength=V)/len(x)
n=len(g['offset'])-1
# Expected log evidence contributed by one independent random word at each offset.
d=z['key']//B;feat=z['key']%B
addr=d*6+feat//V
local=marginal(addr,z['value']*freq[feat%V],6*n).reshape(n,6)
j,k=unpack(g['start'],np.arange(n))
gloss=marginal(j,np.log1p(g['idf'][g['word'][k]])*freq[g['word'][k]],n)
# Mean normalized group context at each natural site. Use length bins.
from contextual_ed_v932 import describe
avg=np.zeros((4,8023),'d')
count=np.zeros(4,'i')
sample=np.random.default_rng(961).choice(len(o)-1,5000,replace=False)
for t,i in enumerate(sample):
    if not t%40:guard()
    ids=x[o[i]:o[i+1]]
    j=min(len(ids)//8,3)
    avg[j]+=unit(describe(ids,prior)[2]).sum(0)
    count[j]+=len(ids)
avg/=count[:,None]
j,k=unpack(g['offset'],np.arange(n))
graph=np.stack([8*marginal(j,m[g['group'][k]]*np.sqrt(g['mass'][k]),n)for m in avg])
K=np.load(A/'ed_v913_dec17/fit.npz')['features'][:130460,64:224].astype('f')
kc=4*(z['dest']@unit(K-z['avg']).mean(0))
assert all(np.isfinite(v).all()for v in (kc,gloss,graph,local))
with (root/'background.npz').open('xb')as f:np.savez(f,kc=kc,gloss=gloss,graph=graph,local=local,counts=count)
with (root/'audit.json').open('x')as f:json.dump(dict(definitions=n,train=28888,sample=len(sample),positions=count.tolist(),
    minmax={k:[float(v.min()),float(v.max())]for k,v in dict(kc=kc,gloss=gloss,graph=graph,local=local).items()}),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
