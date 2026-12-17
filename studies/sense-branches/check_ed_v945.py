"""V945. Predict all positions with a frozen model, no annotations or test indexes."""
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


from usage_ed_v944 import predict
from evidence_ed_v943 import unpack,posterior,marginal
A=Path('research/artifacts')
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
u=np.load(A/'ed_v900_dec17/split.npz');o=u['offsets']
f=np.load(A/'ed_v913_dec17/unlabeled.npz')
assert np.array_equal(f['positions'],np.arange(o[30894],o[-1]))
K=f['features'][o[32229]-o[30894]:,64:224].astype('f')
x=u['ids'][o[32229]:];o=o[32229:]-o[32229]
z=dict(np.load(A/'ed_v944_dec17/usage.npz'))
b=dict(np.load(A/'ed_v943_dec17/evidence.npz'))
own,col=unpack(g['ext'],x);h=g['more'][col]
assert np.array_equal(np.diff(b['ptr']),np.diff(g['ext'])[x])
assert len(own)==632915 and len(x)==len(K)
# Frozen, predeclared comparisons. No top-1 forcing during routing.
kc,local=predict(x,o,own,h,K,z,guard)
sub=own<o[8]
q0,q1=predict(x[:o[8]],o[:9],own[sub],h[sub],K[:o[8]],z,guard)
assert np.array_equal(kc[sub],q0)and np.array_equal(local[sub],q1)
graph=8*b['graph']
gloss=np.log1p(b['gloss'])
old=b['old']
previous=np.where(old>0,np.log(np.maximum(old,1.e-12)),-100.)
prior=np.log(.25+z['size'][h])
fit=4*kc+.7*local
auto=graph+gloss
plans=dict(same_stock=graph+previous,graph=graph,gloss=gloss,unsupervised=auto,
           train_frequency=prior,kc_fit=4*kc,cue_fit=.7*local,learned=fit,
           no_prior=fit+auto,with_prior=prior+fit+.5*auto,prior_fit=prior+fit)
# When no original candidates exist, 'same_stock' is outside its scope.
out=dict(ptr=b['ptr'],address=h)
for k,v in plans.items():
    guard()
    prob=posterior(own,v,len(x))
    assert np.isfinite(prob).all() and np.allclose(marginal(own,prob,len(x)),np.diff(b['ptr'])>0,atol=1e-5)
    out[k]=prob
with (root/'predictions.npz').open('xb')as f:np.savez(f,**out)
with (root/'audit.json').open('x')as f:json.dump(dict(spans=len(x),candidates=len(own),distinct=len(np.unique(h)),observed=int((z['size'][h]>0).sum()),
   repeated_prefix=int(sub.sum()),arms=list(plans)),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
