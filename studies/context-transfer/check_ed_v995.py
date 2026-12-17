"""V995. Pack all permitted unlabeled English usage contexts with independent holdout overlap audit."""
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


import re
A=Path('research/artifacts')
def get(s):return json.loads((A/s).read_bytes())
vocab=get('ed_v900_dec17/keys.json')['vocab']
ix={w:i for i,w in enumerate(vocab)}
def words(s):return re.findall('[a-z]+|[0-9]+',s.lower())
sets=[get('ed_v993_dec17/'+k+'_inputs.json')for k in ('test','lesson')]
seq=[[tuple(ix.get(w,1)for w in words(s))for s in ss]for ss in sets]
def grams(ss,n):return {row[i:i+n] for row in ss for i in range(len(row)-n+1)}
assert len(set(seq[0]+seq[1]))==64
cross={n:len(grams(seq[0],n)&grams(seq[1],n)) for n in [2,3,4,5]}
block=grams(seq[0],5)
r=dict(np.load(A/'ed_v979_dec17/rows.npz'))
x,o=r['x'],r['o']
assert len(x)==14613664 and len(o)==1788209
keys=set(seq[0]);exact=[];sub=[]
for j,(l,h)in enumerate(zip(o,o[1:])):
    if j%16384==0:guard()
    s=tuple(x[l:h].tolist())
    if s in keys:exact.append(j)
    if any(s[k:k+5]in block for k in range(len(s)-4)):sub.append(j)
exclude=np.union1d(exact,sub).astype('i')
keep=np.ones(len(o)-1,bool);keep[exclude]=False
length=np.diff(o)[keep]
xx=x[np.repeat(keep,np.diff(o))]
oo=np.r_[0,length.cumsum()].astype('i')
counts=np.bincount(xx,minlength=len(vocab))
assert len(xx)==oo[-1]
# 0 means missing or OOV. No special treatment of test words.
word=np.flatnonzero((counts>=10)&(np.arange(len(vocab))>=2)).astype('i')
rev=np.zeros(len(vocab),'i');rev[word]=np.arange(1,1+len(word))
ids=rev[xx]
left=np.arange(len(ids),dtype='i')-np.repeat(oo[:-1],length)
right=np.repeat(oo[1:],length)-np.arange(len(ids),dtype='i')-1
guard()
assert left.min()==right.min()==0 and left.max()<=69 and right.max()<=69
# Cap training influence of high frequency centers only. Every retained row can provide context.
rng=np.random.default_rng(995)
valid=(ids>0)
rate=np.minimum(1.,np.sqrt(.002*len(ids)/np.maximum(counts,1)))
valid&=rng.random(len(ids),dtype='f')<rate[xx]
anycue=np.zeros(len(ids),bool)
for d in range(1,6):
    guard()
    diff=(ids[:-d]!=ids[d:])&(right[:-d]>=d)
    anycue[:-d]|=diff&(ids[d:]>0)
    anycue[d:]|=diff&(ids[:-d]>0)
order=np.flatnonzero(valid&anycue).astype('i')
rng.shuffle(order)
assert len(np.unique(order))==len(order)
pool=np.bincount(ids[order],minlength=len(word)+1)
stats=dict(source=len(x),rows=len(length),tokens=len(xx),oov=int((ids==0).sum()),vocab=len(word),
    train=len(order),batches=math.ceil(len(order)/4096),overlap=dict(exact=len(exact),five=len(sub),excluded=len(exclude),lesson_cross=cross),
    serve={k:[int(counts[ix[k]]),int(pool[rev[ix[k]]])]for k in 'serve serves served serving'.split()})
with (root/'train.npz').open('xb')as f:np.savez(f,x=ids,left=left.astype('i1'),right=right.astype('i1'),freq=pool)
with (root/'order.npz').open('xb')as f:np.savez(f,order=order)
with (root/'encoding.npz').open('xb')as f:np.savez(f,rev=rev,word=word,excluded=exclude)
with (root/'audit.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
