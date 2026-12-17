"""V1068. New mixed status chains plus a separated historical challenge and non-synthetic context fragments."""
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
rng=Random(19013685)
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
for key,n,count in [('adv_pair',2,192),('adv_long',512,1)]:
    for ix in range(count):
        guard()
        rows=[]
        for j,f in enumerate(facts(rng,True,n)):
            rows.append(sample(rng,f,op=rng.randrange(1,10),extra=rng.choice(advs),mode=rng.choice([8,10])))
        gaps=[rng.choice(LINKS)for i in range(n-1)]
        r=document(rows,gaps)
        line=r.pop('x')
        add(line,r,key)
# Test cues that are outside the operator vocabulary. Preserve only coarse status in scoring.
for key,phrase,op in [('effort','made an effort to',1),('past_plan','was planning to',2),('intention','meant to',8)]:
    for j in range(24):
        f=facts(rng,True,2)[0]
        x=sample(rng,f,op=op,neg=0,mode=0)
        y=x['y']
        line=y.replace(OPS[op][1]+' to',phrase)
        assert y!=line
        add(line,dict(y=[y],aux=[x['aux']]),key)
V=set(load(900,'keys')['vocab'])
assert all(set(words(x.lower()))<=V for x in texts)
for k,z in [('input',texts),('labels',refs)]:
    with (root/(k+'.json')).open('x')as f:json.dump(z,f)
print(len(texts),sum(len(r['y'])for r in refs))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
