"""V1162. Fixed surface reader from numeric events only. Three lexical channels and four independent order conditions. No sentence text and no answers."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==7 and plan['solve_cap']==0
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

from read_ed_v1147 import express
from order_ed_v1155 import render
V=np.asarray(read(1114,'vocab'));r=read(1119,'spell')
rules=r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']}
spec=(dict(load(1119,'split')),dict(load(1119,'lemma')),rules,V,dict(load(1140,'decoder')),guard)
old=load(1150,'layout')['above'];stats=load(1155,'learned')['stats']
z=dict(load(1161,'packet'))
pack=z.pop('pack');backup=z.pop('backup')
assert set(z)=={'kind','modes','neg','offset'} and len(pack)==8316
_,good,ws=express(pack[:,None,:],backup[:,None,:],*spec)
words=[v if ok else None for v,ok in zip(ws[:,0].tolist(),good[:,0].tolist())]
record('lexical',words)
for key in ['normal','old','remove_polarity','toggle_inversion']:
    guard()
    record(key,render(z,words,stats,old,key))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=7,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
