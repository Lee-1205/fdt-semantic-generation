"""V1078. New mixed status chains plus a separated historical challenge and non-synthetic context fragments."""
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
rng=Random(1078407)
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

known.update(load(1074,'input'))
# Independent author spelling. No derived word table available to this writer.
forms={1:'trying',2:'planning',3:'promising',6:'hoping',8:'intending',9:'attempting'}
for group,n,k in [('novel_mix',2,120),('nested_chain',256,1)]:
    for _ in range(k):
        rows=[]
        for j,f in enumerate(facts(rng,True,n)):
            op=rng.choice(list(forms));neg=rng.randrange(3)
            r=sample(rng,f,op=op,neg=neg,mode=rng.choice([0,1,2,5,8,10]),extra=rng.choice(['','slowly','quietly','quickly']))
            fragment=predicate(f[5],op,neg)
            alternation='was '+('not 'if neg==1 else '')+forms[op]+(' not' if neg==2 else '')+' to '+ACTIONS[f[5]][0]
            assert fragment in r['text']
            r['text']=r['text'].replace(fragment,alternation)
            rows.append(r)
        line=''
        for i,r in enumerate(rows):
            if i:line+=rng.choice([' and ',', but ','; ',', while '])
            line+=r['text']
        add(line[0].upper()+line[1:]+'.',dict(y=[r['y']for r in rows],aux=[r['aux']for r in rows]),group)
# Here promising describes a thing and cannot trigger a promise by the agent.
for i in range(32):
    f=facts(rng,True,2)[0]
    d,a,b,n,_,_,_=f
    v=rng.choice([0,2,4]);f[4]='paintings';f[5]=v
    y=sample(rng,f,op=0,neg=0,mode=0)['y']
    line=y.replace('paintings','promising paintings')
    if line not in texts:add(line,dict(y=[y],aux=[[0,0,0,v]]),'adjective')
V=set(load(900,'keys')['vocab'])
assert all(set(words(x.lower()))<=V for x in texts)
for k,z in [('input',texts),('labels',refs)]:
    with (root/(k+'.json')).open('x')as f:json.dump(z,f)
print(len(texts),sum(len(r['y'])for r in refs))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
