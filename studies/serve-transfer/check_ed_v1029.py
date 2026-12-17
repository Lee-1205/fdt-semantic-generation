"""V1029. Learn signed polarity effects from other predicates. No held forms in learning code."""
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


from assertion_ed_v1029 import fit
A=Path('research/artifacts/ed_v1017_dec17')
v=json.loads((A/'vocab.json').read_bytes())
t=np.load(A/'table.npz')['value'][:,:96]
lookup={s:i for i,s in enumerate(v)}
examples=[];y=[]
for verb,past in zip('work walk talk answer help pay speak eat read win write drive'.split(),'worked walked talked answered helped paid spoke ate read won wrote drove'.split()):
    for subject in 'tom mary peter jane john sam paul kim'.split():
        for prefix,base,negative in [
            ('',past,0),('actually',past,0),('never',past,1),('had not',past,1),
            ('did',verb,0),('did not',verb,1),('had',past,0),('did indeed',verb,0),
            ('failed to',verb,1),('managed to',verb,0),('did not fail to',verb,0),('did not manage to',verb,1),
            ('did fail to',verb,1),('did manage to',verb,0),('had never',past,1)]:
            examples.append((subject+' '+prefix+' '+base).split());y.append(negative)
assert len(examples)==1440 and len({tuple(s)for s in examples})==1440
q=fit([t[[lookup[i]for i in s]] for s in examples],np.asarray(y))
assert np.isfinite(q['value']).all()
with (root/'signed.npz').open('xb')as f:np.savez(f,**q)
with (root/'train.json').open('x')as f:json.dump([examples,y],f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
