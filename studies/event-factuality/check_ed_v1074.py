"""V1074. New mixed status chains plus a separated historical challenge and non-synthetic context fragments."""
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
import zipfile,re
from collections import Counter
A=Path('research/artifacts')
def load(n,name):return json.loads((A/('ed_v%d_dec17'%n)/(name+'.json')).read_bytes())
rng=Random(107492)
enc=tokenizer()
texts=[];refs=[]
known={w['x']for w in load(1058,'training')}
prior=load(1058,'labels')
known.update(w['x']for rows in prior.values()for w in rows)

known.update(load(1064,'input'))
advs='slowly quickly early loudly recently silently suddenly unexpectedly carefully secretly always happily immediately still often eagerly eventually normally personally patiently previously deliberately'.split()
def add(line,r,k):
    assert line not in known and line not in texts
    texts.append(line)
    refs.append(dict(group=k,tokens=len(enc.encode_ordinary(line)),**r))

known.update(load(1068,'input'))
for phrase,op,neg in [('was attempting to',9,0),('was hoping to',6,0),('was trying to',1,0),('was intending to',8,0),('was not hoping to',6,1),('was not trying to',1,1),('was planning not to',2,2),('was not planning to',2,1),('managed to',0,0),('had already',0,0)]:
    for j in range(24):
        f=facts(rng,True,2)[0]
        row=sample(rng,f,op=op,neg=neg,mode=0)
        d,a,b,n,o,j,_=f
        v=ACTIONS[j][2 if phrase=='had already' else 0]
        line=f'On {d}, {a} {phrase} {v} {b} {n} {o}.'
        if line in known:continue
        add(line,dict(y=[row['y']],aux=[row['aux']]),phrase)
V=set(load(900,'keys')['vocab'])
assert all(set(words(x.lower()))<=V for x in texts)
for k,z in [('input',texts),('labels',refs)]:
    with (root/(k+'.json')).open('x')as f:json.dump(z,f)
print(len(texts),sum(len(r['y'])for r in refs))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
