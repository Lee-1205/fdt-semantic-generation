"""V1058. Train and test authoring for scoped factuality. All labels offline."""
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


from status_data_ed_v1058 import *
from data_ed_v779 import tokenizer
from collections import Counter
codec=tokenizer()
train=list(training())
test=panels()
vocab=set(json.loads(Path('research/artifacts/ed_v900_dec17/keys.json').read_bytes())['vocab'])
def save(name,k):
    with (root/(name+'.json')).open('x')as f:json.dump(k,f)
def labels(y):
    t=codec.encode_ordinary(y)
    assert len(t)<16 and codec.decode(t)==y
    return t+[199998]+[-1]*(15-len(t))
def pack(a,n):
    assert len(a)==n and all(len(q['tag'])<=40 for q in a)
    assert all(not set(words(q['x'].lower()))-vocab for q in a)
    assert all(len(set(sum(q['indices'],[])))==12 and q['tag'].count(7)==1 for q in a)
    for q in a:
        for f,y in zip(q['frames'],q['y']):labels(y)
def matrix(fn):return np.array([fn(q)for q in train],dtype='i')
pack(train,8192)
known={q['x']for q in train};assert len(known)==8192
for k,a in test.items():
    guard();pack(a,256)
    assert not known.intersection(q['x'] for q in a)
    for q in a:
        for f in q['frames']:
            assert f[1].lower()in NOVEL and f[2].lower()in NOVEL and f[4]in OTHER
    save(k+'_text',[q['x']for q in a])
save('training',train);save('fit_text',[q['x']for q in train])
save('labels',test)
with (root/'train.npz').open('xb')as f:
    np.savez(f,role=matrix(lambda q:q['tag']+[-100]*(40-len(q['tag']))),aux=matrix(lambda q:q['aux']),target=matrix(lambda q:[labels(y)for y in q['y']]),indices=matrix(lambda q:q['indices']))
order=np.stack([np.random.default_rng(357920+i).permutation(8192)for i in range(12)]).astype('i')
assert all(np.array_equal(np.sort(p),np.arange(8192))for p in order)
with (root/'order.npz').open('xb')as f:np.savez(f,order=order)
save('stats',dict(cells=Counter(str(v[:2])for q in train for v in q['aux']),tokens=sum(len(codec.encode_ordinary(q['x']))for q in train),max_units=max(len(q['tag'])for q in train),max_output=max(len(codec.encode_ordinary(y))for q in train for y in q['y'])))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
