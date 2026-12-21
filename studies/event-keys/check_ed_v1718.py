"""V1718. Dictionary indexing includes unlexicalized nodes in the graph"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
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
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+44*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
# A supervised numeric test of inclusion. A verb has many possible senses.
# This deliberately does not disambiguate them, so report ambiguity separately.
from components_ed_v1096 import unit
from collections import defaultdict
meta=dict(load(1705,'checking'));f=meta['f'];h=meta['h']
P=load(1528,'vectors')['prior']
keys,ix=np.unique(f,return_inverse=True);ix=ix.ravel()
rng=np.random.default_rng(1715);D=unit(rng.standard_normal((int(max(h.max(),meta['parent'].max()))+1,192),dtype='f'))
parent=defaultdict(list)
for a,b in meta['parent']:parent[a].append(b)
assert len(D)==13789 and 0<=meta['parent'].min()<len(D)
up=np.zeros_like(D)
for j,ps in parent.items():
    if j%500==0:guard()
    up[j]=unit(D[ps].sum(0,keepdims=True))[0]
assert np.array_equal(P[keys],P[keys].astype('f'))
o=np.r_[0,np.bincount(ix).cumsum()]
order=ix.argsort(kind='stable')
z=h[order]
assert np.array_equal(np.repeat(keys,np.diff(o)),f[order])
# One global lexicon. Anonymous values, no QA pair arrays or sentence addresses.
save('concepts',key=P[keys],o=o,base=D[z],up=up[z],permuted=D[z][rng.permutation(len(z))])
tick()
record('protocol',dict(senses=len(D),entries=len(z),roots=len(keys),seed=1715,cos_gate=.90,
    note='Dictionary incidence supervision. Only one level of broader senses. Reverse entailment direction under negation.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
