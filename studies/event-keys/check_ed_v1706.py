"""V1706. Stress association and opposite sense links without tuning"""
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
    assert free>82*2**30+512*2**20+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==25 and plan['solve_cap']==0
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
from components_ed_v1096 import unit
from collections import defaultdict
L=read(1096,'roots');idx={w:k for k,w in enumerate(L)}
bank=dict(load(1698,'semantic'));g=dict(load(1705,'meaning'));meta=dict(load(1705,'checking'))
m=dict(load(1698,'proof'));V=load(1528,'vectors')['prior']
sense=np.zeros((len(L),512),'f');sense[m['keys']]=bank['direction']
both=unit(np.column_stack([sense,g['combined']*.5]))
mat=[V,sense,g['gloss'],g['combined'],g['perm'],both]
present=np.zeros(len(V),bool);present[m['keys']]=True
shared=defaultdict(set);lemma=defaultdict(set);above=defaultdict(set)
for key,h in zip(m['root'],m['h']):shared[key].add(h)
for key,h in zip(meta['f'],meta['h']):lemma[key].add(h)
for h,p in meta['parent']:above[h].add(p)
def flag(i,j):
    return [bool(shared[i]&shared[j]),bool(lemma[i]&lemma[j]),any(above[h]&lemma[j] for h in lemma[i]) or any(above[h]&lemma[i] for h in lemma[j])]
# Fixed scoring, irrespective of observed ratings.
def compute(a,b):
    s=[]
    for x in mat:
        tick()
        s.append((x[a]*x[b]).sum(1))
    return np.stack(s,1)
q=A/'ed_simlex_dec21/SimLex-999.txt'
pairs=[]
for j,line in enumerate(q.read_text('utf8').splitlines()[1:]):
    a,b,pos,*_=line.split()
    if pos=='V' and a in idx and b in idx and present[idx[a]] and present[idx[b]]:pairs.append((j,idx[a],idx[b]))
r,x,y=np.array(pairs).T;assert len(r)==219
flags=np.array([flag(i,j) for i,j in zip(x,y)])
sa=compute(x,y)
# Sense-level opposite edges expand to cross products of all synonyms. A stress set, not clean binary antonyms.
a,b=meta['ant'].T
tests=compute(a,b)
valid=present[a]&present[b]
rng=np.random.default_rng(1706)
other=rng.permutation(b)
random=compute(a,other)
save('scores',r=r,s=sa,flags=flags,ant=tests,valid=valid,random=random,other=other)
record('policy',dict(methods=['prior','supervised','gloss','graph','shuffled','blend'],threshold=.15,shared_weight=.8,graph_weight=.2,seed=1706))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
