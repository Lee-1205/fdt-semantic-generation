"""V962. Offset-adjusted definition scores for all sites from frozen precomputed probabilities."""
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


from background_ed_v962 import score
A=Path('research/artifacts')
base=dict(np.load(A/'ed_v961_dec17/background.npz'))
for name,source in [('switch','956'),('repeat','959'),('corpus','945')]:
    guard()
    if name=='corpus':
        r=dict(np.load(A/'ed_v945_dec17/predictions.npz'))
        o=np.load(A/'ed_v900_dec17/split.npz')['offsets'][32229:]
        o=o-o[0];h=r['address']
    else:
        r=dict(np.load(A/('ed_v'+source+'_dec17/scoped.npz')))
        h=r['key'];o=r['o']
    ptr=r['ptr']
    assert ptr[-1]==len(h) and o[-1]==len(ptr)-1
    q=score(ptr,h,r['no_prior'],o,base)
    stop=o[4];last=ptr[stop]
    assert np.array_equal(score(ptr[:stop+1],h[:last],r['no_prior'][:last],o[:5],base),q[:last])
    assert np.isfinite(q).all()
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,raw=r['no_prior'],centered=q)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
