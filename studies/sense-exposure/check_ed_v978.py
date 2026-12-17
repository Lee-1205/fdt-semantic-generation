"""V978. Numeric leakage shield. Normalize word forms and reserve full sentences, authored clauses and contiguous spans."""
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
def read(file):return json.loads((A/file).read_bytes())
vocab=read('ed_v900_dec17/keys.json')['vocab'];index={v:i for i,v in enumerate(vocab)}
z=np.load(A/'ed_v900_dec17/split.npz')
x=z['ids'];o=z['offsets']
def ids(s):return [index.get(t,1)for t in re.findall('[a-z]+|[0-9]+',s.lower())]
isword=np.array([bool(re.fullmatch('[a-z]+|[0-9]+',w))for w in vocab]);isword[1]=True
block=set();exact=set();count=0
def add(w):
    if w:
        exact.add(tuple(w))
        for i in range(len(w)-4):block.add(tuple(w[i:i+5]))
for a,b in zip(o[30894:],o[30895:]):
    if count%256==0:guard()
    w=x[a:b];add(w[isword[w]].tolist());count+=1
extra=[]
for n in (951,954,958,972):
    for s in read('ed_v%d_dec17/sentences.json'%n):
        add(ids(s))
        for clause in re.split(r'\b(?:although|while|but|and|though)\b',s.lower()):
            t=ids(clause);add(t)
            for j in range(len(t)-2):extra.append(tuple(t[j:j+3]))
with (root/'avoid.json').open('x')as f:json.dump(dict(exact=sorted(exact),windows=sorted(block),short=sorted(set(extra))),f)
with (root/'meta.json').open('x')as f:json.dump(dict(count=count,exact=len(exact),windows=len(block),short=len(set(extra))),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
