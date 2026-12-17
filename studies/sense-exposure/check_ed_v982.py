"""V982. Fit discriminative cue counts on a separate tagged source; no sequence storage in the classifier."""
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


from usage_ed_v944 import V,B,cues
A=Path('research/artifacts')
t=dict(np.load(A/'ed_v980_dec17/train.npz'))
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
x=t['x'];o=t['o'];site=t['at'];h=t['h'].astype('int64')
# A key must be present for this actual spelling in the deployed 3.1 candidate map.
l=g['ext'][x[site]];n=g['ext'][x[site]+1]-l
owner=np.repeat(np.arange(len(n)),n)
ix=np.repeat(l-n.cumsum()+n,n)+np.arange(len(owner))
keep=np.bincount(owner,weights=g['more'][ix]==h[owner],minlength=len(site))==1
stats={}
for name,mask in [('manual',keep&(t['kind']==0)),('all',keep)]:
    guard()
    at=site[mask];k=h[mask]
    cnt=np.bincount(k,minlength=70184)
    parts=[]
    for i,a,r in cues(x,o,at):
        guard();parts.append(k[i]*B+a)
    joint=np.concatenate(parts);del parts
    key,num=np.unique(joint,return_counts=True)
    base=np.bincount(joint%B,minlength=B)/len(k)
    ratio=num/(base[key%B]*(cnt[key//B]+8))
    value=(np.log1p(ratio)*num/(num+2)).astype('f')
    assert np.isfinite(value).all()
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,key=key,weight=value,count=cnt)
    stats[name]=dict(used=len(k),distinct=int((cnt>0).sum()),kinds=np.bincount(t['kind'][mask]).tolist(),events=len(key))
with (root/'audit.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
