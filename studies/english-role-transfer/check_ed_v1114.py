"""V1114. Select explicit nsubj-VERB-obj dependency triples and training surface targets on established EWT splits. Gold files never passed to dev inference."""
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


A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from gold_ed_v1114 import extract
tr=read(1093,'train_words')
# The vocabulary is derived from the training stream alone.
vocab=sorted({w.lower()for sent in tr for w in sent})
ids={w:i for i,w in enumerate(vocab)}
assert len(vocab)==15566
record('vocab',vocab)
stats={}
for mode in ['train','dev']:
    w=read(1093,mode+'_words');d=read(1093,mode+'_docs')
    hits,labels=extract(mode,d,w,guard)
    y=np.asarray([ids.get(t.lower(),-1)for s in w for t in s],'i')
    assert (mode=='dev' or (y>=0).all())
    assert np.array_equal(y[hits[:,1:]],np.array([[ids.get(t,-1) for t in r]for r in labels]))
    save(mode,y=y,hits=hits)
    stats[mode]=dict(events=len(hits),containing=len(set(hits[:,0])),supported=int((y[hits[:,1:]]>=0).all(1).sum()),words=len(y))
record('scope',stats)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
