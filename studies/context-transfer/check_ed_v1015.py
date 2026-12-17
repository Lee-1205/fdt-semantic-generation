"""V1015. Missing source candidates count as errors. Score held semantic-to-parent transfer and within-spelling control; exploratory gate split."""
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


def path(n):return Path('research/artifacts/ed_v%d_dec17'%n)
def get(f):return json.loads(f.read_bytes())
net=dict(np.load(path(1013)/'natural.npz'))
oracle=dict(np.load(path(1013)/'basis.npz'))
ev=np.load(path(1009)/'evaluation.npz')
y=ev['y'];h=ev['test'];tr=ev['train']
cnt=np.load(path(998)/'memory2489.npz')['count8']
obs=np.load('research/artifacts/ed_v946c_dec17/choice.npz')
a=obs['test'];b=obs['gold']
ctrl=np.load(path(1012)/'control.npz')
ix=ctrl['ix'];swap=ctrl['dest']
ordered=np.searchsorted(ix,a)
valid=np.isin(b,np.r_[h,tr])
covered=np.isin(a,ix)
assert np.array_equal(covered,obs['width']>0)
denominator=valid.copy()
valid&=covered
assert np.all(ix[ordered[valid]]==a[valid])
q={};detail={}
target=np.full(len(ix),-1)
target[ordered[valid]]=y[b[valid]]
changed=valid.copy();changed[valid]=(target[swap[ordered[valid]]]>=0)&(target[swap[ordered[valid]]]!=y[b[valid]])
words=get(path(1009)/'english.json')
for m in net:
    p=net[m];d=oracle[m]
    r={}
    for name,indices in [('seen',tr),('held',h)]:
        eligible=np.isin(b,indices)
        pos=eligible&covered
        rows=ordered[pos]
        ans=y[b[pos]]
        r[name]=dict(pure=[int((d[indices]==y[indices]).sum()),len(indices)],
            applied=[int((p[rows]==ans).sum()),int(eligible.sum())],no_candidate=int((eligible&~covered).sum()),permuted=int((p[swap[rows]]==ans).sum()),
            changed=[int((p[ordered[pos&changed]]==y[b[pos&changed]]).sum()),int((p[swap[ordered[pos&changed]]]==y[b[pos&changed]]).sum()),int((pos&changed).sum())])
    for name in ['test','fresh']:
        pack=np.load(path(1013)/(name+'.npz'))[m]
        rows=get(path(1011)/'readout.json')[name+'_joint']
        r[name]=[sum(words[pack[t['site']]]==t['target'] for t in rows if t['guided']==s)for s in [True,False]]
    r['bins']=[]
    for l,u in [(0,1),(1,2),(2,5),(5,20),(20,999999)]:
        rows=h[(cnt[h]>=l)&(cnt[h]<u)]
        r['bins'].append([int((d[rows]==y[rows]).sum()),len(rows)])
    q[m]=r
    if m in ('graph','joint'):
        old=np.load('runs/ed_v1010_dec17/'+m+'.npz')['basis']
        detail[m]=int((d!=old).sum())
with (root/'summary.json').open('x')as f:json.dump(dict(arms=q,source=len(a),excluded=int((~denominator).sum()),missing=int((denominator&~covered).sum()),device_disagreement=detail),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
