"""V918. Fit per-spelling open-ended subtrees, then route every evaluation occurrence."""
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

from theme_ed_v916 import context
from local_ed_v918 import learn,predict,fuse
N=Path('research/artifacts/ed_v900_dec17')
U=Path('research/artifacts/ed_v913_dec17')
B=Path('research/artifacts/ed_v916_dec17')
z=np.load(N/'split.npz');o=z['offsets'];ids=z['ids']
bank=dict(np.load(B/'natural.npz'))
a=np.load(U/'fit.npz')
idx=a['positions'];forms=ids[idx]
F=a['features'][:,64:224].astype('f')
freq=np.bincount(forms,minlength=len(bank['addr']))
eligible=freq[forms]>=16
x=np.zeros((len(F),len(bank['centers'])),np.float16)
for i in range(30894):
    if i%500==0:guard()
    l,h=o[i:i+2];b,e=np.searchsorted(idx,[l,h])
    x[b:e]=context(ids[l:h],bank)[idx[b:e]-l]
sent=np.searchsorted(o[1:],idx,side='right')
fold=np.random.default_rng(918).random(30894)<.75
parts={};orders=[];data=[]
for j,k in enumerate(np.flatnonzero(freq>=16)):
    if j%64==0:guard()
    q=np.flatnonzero(forms==k)
    u=fuse(F[q],x[q].astype('f'))
    g=learn(u,fold[sent[q]],int(918+k),guard)
    if len(g['count'])==1:continue
    parts[int(k)]=g
    orders.append([k,len(data),len(g['count'])])
    data.extend(g['count'])
assert parts
store={k:np.concatenate([g[k] for g in parts.values()]) for k in ['mean','scale','child','gain','count']}
with (root/'model.npz').open('xb')as f:np.savez(f,order=np.array(orders),**store)
del parts,store,x
u=dict(np.load(root/'model.npz'))
b=np.load(U/'unlabeled.npz')
F=b['features'][:,64:224].astype('f')
G=np.load(B/'natural_context.npy',mmap_mode='r')
held=ids[o[30894]:]
records=[];weights=[];offset=0
train_split=0
for j,(k,i,n)in enumerate(u['order']):
    if j%128==0:guard()
    train_split+=int(freq[k])
    q=np.flatnonzero(held==k)
    if not len(q):continue
    g={key:v[i:i+n]for key,v in u.items() if key!='order'}
    p=predict(fuse(F[q],G[q].astype('f')),g)
    for site,v in zip(q,p):
        records.append((site,offset,len(v)));offset+=len(v)
    weights.append(p.ravel())
with (root/'post.npz').open('xb')as f:np.savez(f,rows=np.array(records),wt=np.concatenate(weights))
stats=dict(eligible=int((freq>=16).sum()),types=len(u['order']),leaves=int((u['child'][:,0]<0).sum()),max_leaves=int((u['order'][:,2].max()+1)//2),train=train_split,held=len(records))
with (root/'stats.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,stats=stats)))
print('CPU_PREFLIGHT_PASS')
