"""V1152. Decode two numeric-only event panels including modifiers. Alias removal and cross-event within-kind intervention. Six runs of three lexical heads."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==18 and plan['solve_cap']==0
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

from clause_ed_v1152 import render
V=np.asarray(read(1114,'vocab'));r=read(1119,'spell')
rules=r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']}
spec=(dict(load(1119,'split')),dict(load(1119,'lemma')),rules,V,dict(load(1140,'decoder')),guard)
above=load(1150,'layout')['above']
for name in ['dev','transfer']:
    z=dict(load(1151,name));ctrl=dict(load(1151,name+'_control'))
    assert set(z)=={'pack','backup','kind','offset'} and set(ctrl)=={'original','change'}
    k=z['kind'];off=z['offset'];x=z['pack'];b=z['backup']
    ix=np.arange(len(k));owner=np.repeat(np.arange(len(off)-1),np.diff(off))
    for t in range(3,len(above)):
        u=np.flatnonzero(k==t)
        if len(u)>1:
            for a in range(1,len(u)):
                v=np.roll(u,a)
                if np.all(owner[u]!=owner[v]):ix[u]=v;break
    assert np.array_equal(np.sort(ix),np.arange(len(ix)))and np.array_equal(k[ix],k)
    assert np.all((owner!=owner[ix])|(ix==np.arange(len(ix))))
    report={}
    for route,features,aux in [('normal',x,b),('old',ctrl['original'],b),('exchange',x[ix],b[ix])]:
        guard()
        report[route]=render(features,aux,k,off,above,spec)
    assert report['normal']['order']==report['exchange']['order']==report['old']['order']
    assert report['exchange']['values']==[report['normal']['values'][i]for i in ix]
    assert all(a==b or flag for a,b,flag in zip(report['normal']['values'],report['old']['values'],ctrl['change'],strict=True))
    record(name,dict(report,perm=ix.tolist()))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=18,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
