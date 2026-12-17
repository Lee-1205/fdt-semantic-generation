"""V916. Automatic topology by unlabelled word co-occurrence and shuffled control."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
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
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

from theme_ed_v916 import fit,context
N=Path('research/artifacts/ed_v900_dec17')
a=np.load(N/'split.npz');x=a['ids'];o=a['offsets'];vocab=json.loads((N/'keys.json').read_bytes())['vocab']
summary={}
for key in ('natural','shuffle'):
    source=x[:o[30894]]
    if key=='shuffle':source=np.random.default_rng(916).permutation(source)
    b=fit(source,o[:30895],vocab,guard)
    guard()
    assert np.isfinite(b['bank']).all()
    with (root/(key+'.npz')).open('xb')as f:np.savez(f,**b)
    b=dict(np.load(root/(key+'.npz')))
    assert b['bank'].shape[1]<2400
    out=np.zeros((len(x)-o[30894],b['bank'].shape[1]),np.float16)
    for i in range(30894,len(o)-1):
        if i%128==0:guard()
        l,h=o[i:i+2]
        out[l-o[30894]:h-o[30894]]=context(x[l:h],b)
    assert np.isfinite(out).all()
    s=x[o[-2]:o[-1]]
    assert np.array_equal(context(s,b).astype(np.float16),out[-len(s):])
    summary[key]=[int(len(b['word'])),len(b['centers']),int(b['passes']),int((out.sum(1)>0).sum())]
    with (root/(key+'_context.npy')).open('xb')as f:np.save(f,out)
    del out
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,stats=summary)))
print('CPU_PREFLIGHT_PASS')
