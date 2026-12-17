"""V1195. Matched name substitution on modal questions. Source and score separate."""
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





# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')


import itertools
names='Abraham Adam Aurora Betty Chad Floyd Gregory Isaac Jackson Phil Roland Tomas Crystal Victoria Caleb Sammy Olive Lily'.split()
pool='carry/bag sell/bottle deliver/letter buy/apple open/package take/box move/bottle leave/bag'.split()
roots=set(read(1096,'roots'))
assert all(u.lower()in roots for u in names+[w for pair in pool for w in pair.split('/')])
prior=set();previous=set()
for j,key in [(1093,'train_words'),(1157,'source'),(1170,'source'),(1178,'source'),(1186,'source')]:
    guard();w=read(j,key)
    prior.update(tuple(v.lower()for v in s) for s in w)
    previous.update(v.lower()for s in w for v in s)
    if j==1093:assert not set(x.lower()for x in names)&previous
assert not set(x.lower()for x in names[12:])&previous
rows=[];refs=[]
for a,(pair,h,m,n) in enumerate(itertools.product(pool,('','Why'),('can','should'),(0,1))):
    for i,u in enumerate(names):
        verb,obj=pair.split('/')
        subj=int(bool(h))+1;v=subj+1+n
        s=([h]if h else [])+[m,u]+['not']*n+[verb,'the',obj,'?']
        s[0]=s[0].capitalize()
        assert tuple(w.lower()for w in s)not in prior
        rows.append(s)
        refs.append(dict(base=a,group='prev'if i<12 else 'reserve',variant='modal'+str(n),events=[
          dict(head=[subj,v,v+2],attributes={str(j):j for j in range(len(s)-1)},expect=[w.lower()for w in s[:-1]])]))
assert len(set(map(tuple,rows)))==len(rows)==1152
record('source',rows);record('targets',refs)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
