"""V943. Frozen unsupervised late routing of all sentence positions."""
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


from evidence_ed_v943 import expand
A=Path("research/artifacts")
u=np.load(A/'ed_v900_dec17/split.npz')
o=u['offsets'];x=u['ids'][o[32229]:];o=o[32229:]-o[32229]
prior=dict(np.load(A/'ed_v933_dec17/graph.npz'))
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
hit=np.zeros(len(g['idf']),bool)
ptr=np.r_[0,np.cumsum(np.diff(g['ext'])[x])]
assert len(o)==6610
result=np.zeros((ptr[-1],3),'f')
for i,(l,h)in enumerate(zip(o,o[1:])):
    if i%32==0:guard()
    val=expand(x[l:h],prior,g,hit)
    if not i%500:assert np.array_equal(val,expand(x[l:h],prior,g,hit))
    result[ptr[l]:ptr[h]]=val
assert np.all(np.isfinite(result)) and not hit.any()
assert (result>=0).all() and result[:,1].max()<=1.00001
with (root/'evidence.npz').open('xb')as f:np.savez(f,ptr=ptr,old=result[:,0],graph=result[:,1],gloss=result[:,2])
with (root/'audit.json').open('x')as f:json.dump(dict(sentences=len(o)-1,positions=len(x),branches=len(result),nonzero=(result>0).sum(0).tolist(),maximum=result.max(0).tolist()),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
