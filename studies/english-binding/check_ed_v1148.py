"""V1148. Keep the guard clock local to the wrapper. 24 role choices, 6 expression batches times three readouts. Old projections to be independently checked."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==42 and plan['solve_cap']==0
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

from read_ed_v1147 import binding,express
d=Path('runs/ed_v1146_dec17')
p=json.loads((d/'plan.json').read_bytes())
assert sha(d/'plan.json')=='ecbd72f1144e8303a93c19b4e27845328a4038b2a6213ba890954aea80e06cbf' and '0.75' in p['policy']
result=json.loads((d/'result.json').read_bytes())
V=np.asarray(read(1114,'vocab'));r=read(1119,'spell')
rules=(r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']})
spec=(dict(load(1119,'split')),dict(load(1119,'lemma')),rules,V,dict(load(1140,'decoder')),guard)
for name in ('dev','transfer','swap'):
    z=dict(load(1145,name));o=z['o'];X=z['X'];extra=load(1145,name+'_extra')['p']
    inds={}
    for arm in p['variants']:
        path=d/(arm+'.npz')
        assert sha(path)==result['exports'][path.name]
        with np.load(path,allow_pickle=False)as f:
            for mode in p['conditions']:
                key=arm+'_'+mode
                a={k:f[name+'_'+mode+'_'+k]for k in ['indices','scores','logit']}
                inds[key]=binding(a,o)
    # Only identical role-position tuples share a readout. No reference examples.
    old=(load(1133,'index')['ix']if name=='swap'else load(1129,name+'_role')['combined'])
    union=np.unique(np.concatenate([old]+list(inds.values())),axis=0)
    at=union[:,1:];pack=X[at];fill=extra[at]
    y,keep,surface=express(pack,fill,*spec)
    lookup={tuple(row):j for j,row in enumerate(union)}
    def select(h):return np.asarray([lookup[tuple(row)]for row in h])
    # Compare role-swap equivariance without reading any source words.
    rev,_,_=express(pack[:,::-1],fill[:,::-1],*spec)
    assert all((b is None if a is None else b==a[::-1])for a,b in zip(y,rev,strict=True))
    save(name,**inds,union=union,keep=keep,surface=surface)
    record(name,{k:[y[j]for j in select(h)]for k,h in dict(inds,previous=old).items()})


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=42,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
