"""V1009. Construct the English general word task on stable dictionary parents only. No test input text or context scoring labels."""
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


from collections import Counter,defaultdict
import zipfile
A=Path('research/artifacts')
def get(f):return json.loads((A/f).read_bytes())
mapping=get('ed_v942_dec17/translation.json')
lesson=set(get('ed_v993_dec17/lesson_labels.json'))
by_id={};syn={};parents={}
with zipfile.ZipFile(A/'ed_v898_dec17/wordnet31.zip')as z:
    for ln in z.open('wordnet31/index.sense'):
        k,off,*_=ln.decode('latin1').split()
        if k not in mapping:continue
        pos={'1':'n','2':'v'}[k.split('%')[1][0]]
        pair=(pos,off);h=mapping[k][0]
        assert h not in by_id or by_id[h]==pair
        by_id[h]=pair
    for pos in ['noun','verb']:
        for j,ln in enumerate(z.open('wordnet31/data.'+pos)):
            if not j%4096:guard()
            if ln.startswith(b' '):continue
            a=ln.decode('latin1').split('|')[0].split()
            k=(a[2],a[0]);ix=4+int(a[3],16)*2
            syn[k]=[w.lower()for w in a[4:ix:2]if w.isascii()and w.isalpha()and len(w)>1]
            parents[k]=[(a[t+2],a[t+1])for t in range(ix+1,ix+1+4*int(a[ix]),4)if a[t]=='@']
assert len(by_id)==70184
words={};bucket=np.zeros(70184,'i')
for h,k in by_id.items():
    cand=[w for p in parents[k] for w in syn.get(p,[])if w not in syn[k]]
    if not cand:continue
    words[h]=cand[0]
    # Four lesson concepts are seen by design. Others assigned before label support filtering.
    bucket[h]=1 if k[0]=='v' and k[1]in lesson else 2 if hashlib.sha256(('parent1009:'+str(h)).encode()).digest()[0]<51 else 1
count=Counter(w for i,w in words.items()if bucket[i]==1)
vocab=sorted(k for k,n in count.items()if n>=2)
ix={k:i for i,k in enumerate(vocab)}
y=np.array([ix.get(words.get(i),-1)for i in range(70184)],'i')
b=np.load(A/'ed_v1008_dec17/basis.npz')
a=np.column_stack([b['graph'],b['usage']])
eligible=(y>=0)&(np.linalg.norm(b['graph'],axis=1)>0)
tr=np.flatnonzero((bucket==1)&eligible)
ev=np.flatnonzero((bucket==2)&eligible)
assert len(set(tr)&set(ev))==0
rg=np.random.default_rng(1009)
order=np.stack([rg.permutation(len(tr)).astype('i')for _ in range(24)])
assert all(np.array_equal(np.sort(v),np.arange(len(tr)))for v in order)
with (root/'train.npz').open('xb')as f:np.savez(f,value=a[tr],y=y[tr])
with (root/'order.npz').open('xb')as f:np.savez(f,order=order)
with (root/'basis.npz').open('xb')as f:np.savez(f,value=a)
with (root/'evaluation.npz').open('xb')as f:np.savez(f,train=tr,test=ev,y=y,bucket=bucket)
with (root/'english.json').open('x')as f:json.dump(vocab,f)
stats=dict(vocab=len(vocab),total=len(words),eligible=int(eligible.sum()),train=len(tr),held=len(ev),never_seen=int((~np.isin(y[ev],y[tr])).sum()),
    lessons={k[1]:[i,words[i],int(y[i]),int(eligible[i])]for i,k in by_id.items()if k[0]=='v'and k[1]in lesson},
    batches=math.ceil(len(tr)/512),eval=math.ceil(len(a)/1024))
with (root/'audit.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
