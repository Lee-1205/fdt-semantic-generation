"""V927. TRAIN only induction. No score file, no neural calls."""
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


from reciprocal_ed_v927 import layout,view,fit_prior,grow,unpack,predict
N=Path('research/artifacts/ed_v900_dec17')
z=np.load(N/'split.npz');o=z['offsets'][:30895]
x=z['ids'][:o[-1]];s=layout(o)
v=json.loads((N/'keys.json').read_bytes())['vocab']
assert len(x)==713890 and x.min()>0 and len(x)==len(s)
bank=fit_prior(x,s,len(v),guard)
fold=np.random.default_rng(927).random(len(o)-1)<.72
freq=bank['frequency']
words=np.flatnonzero((freq>=24)&np.array([w.isalpha()and len(w)>1 for w in v]))
sort=np.argsort(x,kind='stable')
offset=np.r_[0,freq.cumsum()]
order=[];models=[];size=0;tails=0;total=0
for i,k in enumerate(words):
    if i%32==0:guard()
    j=sort[offset[k]:offset[k+1]]
    left,right=[view(x,s,j,side,bank)for side in [-1,1]]
    tree=grow(left,right,fold[s[j]],guard)
    m=len(tree['kids'])
    total+=len(j)
    if m==1:continue
    assert (tree['kids'][:,0]<0).sum()==(m+1)//2
    p=predict(left,right,tree)
    order.append([int(k),size,m]);models.append(tree);size+=m;tails+=p.shape[1]
assert tails>0
bank.update({n:np.concatenate([t[n]for t in models])for n in tree})
bank['order']=np.array(order)
with (root/'model.npz').open('xb')as f:np.savez(f,**bank)
z0=dict(np.load(root/'model.npz'));assert all(np.array_equal(z0[k],v0)for k,v0 in bank.items())
trees=unpack(z0)
summary=dict(eligible=len(words),positions=total,split=len(order),leaves=tails,nodes=size,max_leaves=max((m+1)//2 for k,j,m in order),
    examples={v[k]:(m+1)//2 for k,j,m in order if v[k]in 'order light case note house pupil line form bank run time charge water see'.split()})
with (root/'fit.json').open('x')as f:json.dump(summary,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,summary=summary,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
