"""V1142. Three routes on frozen projections. Rotate recovered vectors or select by grammar alone given the same eligibility. Check order and preservation."""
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

from realize_ed_v1137 import realize
U=dict(load(1140,'decoder'))
V=np.array(read(1114,'vocab'))
def decode(X,missing,new,method):
    p=X[:,:,:192];g=X[:,:,192:241].argmax(2)
    sim=p@U['W'].T
    # Enforce the same predicted grammar and ambiguity rejection for common forms.
    allowed=g[:,:,None]==U['G']
    votes=np.where(allowed,U['count'],0)
    match=(sim>=.99)&allowed
    if method=='tag':
        votes=allowed*U['count']
    else:
        votes=votes*match
    best=votes.argmax(2)
    keep=missing & new &(votes.max(2)>0)
    return keep,U['out'][best]
for name in ('dev','transfer','swap'):
    z=dict(load(1136,name))
    t=dict(load(1141,name))
    info={};details={}
    before=realize(z,V)
    new=t['add']
    assert not (new & z['ready']).any()
    for key in ['normal','shuffled','tag']:
        guard()
        X=t['shuffled' if key=='shuffled'else 'normal']
        ok,y=decode(X,~z['ready'],new,key)
        a,b=decode(X[:,::-1],~z['ready'][:,::-1],new[:,::-1],key)
        assert np.array_equal(ok,a[:,::-1])and np.array_equal(y[ok],b[:,::-1][ok])
        m=dict(z,keep=z['keep']|ok,choice=np.where(ok,y,z['choice']))
        values=realize(m,V)
        assert all(q is None or q==v for q,v in zip(before,values,strict=True))
        info[key]=values
        details[key]=ok
    record(name,info)
    save(name,**details)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=18,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
