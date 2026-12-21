"""V1384. Isolate attached versus remote changes with identical base forms and predicted morphology, frozen context and hypernym probe."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+24*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==80 and plan['solve_cap']==0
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



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
from grammar_ed_v1187 import encode
from morph_ed_v1094 import TARGET
from signed_ed_v1107 import neighbours,features
from change_ed_v1263 import Change
from edges_ed_v1254 import detect
import torch
torch.set_num_threads(1)
g=read(1094,'grammar');idx={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as f:bank={k:f[k]for k in ('D','soft','counts','lex')}
a=dict(load(1377,'fresh_routing'))
tags=load(1377,'fresh_trusted_audit')['tags']
words=[w for row in read(1365,'source')for w in row]
marks=np.array([TARGET.index(w)+1 if w in TARGET else 0 for w in g['tags']])[tags]
verbs=np.flatnonzero(np.isin(marks,[1,2,3,4,5,6]))
model=Change(load);missing=np.r_[np.unpackbits(load(1254,'edges')['bits']).astype(bool),True]
for name in ('o','cut'):
    o=a[name]
    lines=[words[l:r]for l,r in zip(o,o[1:])]
    tick()
    z=encode(lines,g,bank,idx,guard,tags)
    t=detect(z['p'],z['pw'],missing,guard)
    z.update(mark=marks)
    s=neighbours(marks,o)
    def calc(sel):
        tick(2)
        X=features(z,o,s,sel,bank['D'])
        y=model.scores(X,t[sel],guard)['primary']
        assert np.isfinite(y).all() and y.shape==(len(sel),1662)
        return X,y.argmax(1)
    results=[calc(verbs[l:l+512])for l in range(0,len(verbs),512)]
    x,y=(np.concatenate(v)for v in zip(*results))
    P=x[:,:201];C=x[:,201:297]
    assert np.array_equal(calc(verbs[:128])[1],y[:128])
    if name=='o':base=P
    else:assert np.array_equal(P,base)
    save(name,sites=verbs,prior=P,c=C,signed=x[:,393:489],prediction=y)
assert not torch.cuda.is_initialized()

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
