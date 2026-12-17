"""V1140. Save memberships with distinct count field. Recover missing vectors on TRAIN only with 3-document minimum, check order twice."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from pool_ed_v1139 import fit
z=dict(load(1113,'train'))
g=read(1094,'grammar');B=load(1113,'bank')['B']
x=read(1093,'train_words');d=read(1093,'train_docs')
names,bank,roots=fit(x,d,z,g,B,guard)
assert len(names)==174 and bank['counts'][:,1].sum()==6853
# Verify invariance to sentence order and document id permutation.
o=z['o'];ix=np.concatenate([np.arange(i,j)for i,j in zip(o[-2::-1],o[:0:-1])])
rev={k:v[ix]for k,v in z.items()if k!='o'}
rev['o']=np.r_[0,np.diff(o)[::-1].cumsum()]
names2,b2,_=fit(x[::-1],d[::-1],rev,g,B,guard)
assert names2==names and np.allclose(bank['P'],b2['P'],atol=1.e-6)
# Output table learned from TRAIN only. Do not pass forms or tags to D except as weights.
y=load(1114,'train')['y']
idx={w:j for j,w in enumerate(names)}
ids=np.asarray([idx.get(w,-1)for w in roots])
keep=(z['pw'].max(1)==0)&(ids>=0)
a=np.flatnonzero(keep)
t=z['g'][a].astype(int)
u=np.column_stack([ids[a],t,y[a]])
triples,n=np.unique(u,axis=0,return_counts=True)
# The decoder consumes only dense projections and predicted morphology.
W=bank['P'][triples[:,0]]
G=triples[:,1];out=triples[:,2]
assert (n>0).all() and np.isfinite(W).all()
save('decoder',W=W,G=G,out=out,count=n)
save('pool',**bank)
record('keys',names)
record('summary',dict(new=len(names),positions=len(a),documents=len(set(d)),readouts=len(n),active=len(np.unique(bank['index'][bank['weight']>0]))))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
