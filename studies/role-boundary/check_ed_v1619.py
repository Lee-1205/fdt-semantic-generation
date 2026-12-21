"""V1619. Cross-fitted syntactic evidence on the frozen shared fuzzy projection."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1605 import Watch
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
    assert sample['peak_private']<1500*2**20 and sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==85 and plan['solve_cap']==0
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
# Five deterministic word-disjoint folds for a diagnostic readout. The base
# encoder has seen vocabulary before. No examples at sentence inference.
g=read(1094,'grammar');lex=read(1096,'roots')
P=load(1528,'vectors')['prior']
counts=np.array([g['seen'].get(x,np.zeros(len(g['tags']))) for x in lex])
groups=[('NNP','NNPS'),('JJ','JJR','JJS'),('VB','VBP','VBZ','VBG','VBD','VBN'),('NN','NNS')]
mass=np.array([counts[:,[g['tags'].index(k) for k in grp]].sum(1)for grp in groups]).T
valid=(counts.sum(1)>0)&(mass.max(1)*2>counts.sum(1))
y=mass.argmax(1)
fold=np.array([int.from_bytes(hashlib.sha256(term.encode()).digest()[:4],'big')%5 for term in lex])
rng=np.random.default_rng(1619)
counts=np.zeros((len(P),4,4),'i2')
for k in range(5):
    tr=np.flatnonzero(valid&(fold!=k));dev=np.flatnonzero(fold==k)
    assert not np.intersect1d(tr,dev).size
    labels=np.stack([y[tr]]+[rng.permutation(y[tr])for j in range(3)])
    for t in range(0,len(dev),192):
        tick()
        ids=dev[t:t+192];v=P[ids]@P[tr].T
        v[v>.9999]=-10
        nb=np.argpartition(-v,8,axis=1)[:,:9]
        assert np.isfinite(v).all() and (np.take_along_axis(v,nb,axis=1)>-1).all()
        counts[ids]=np.stack([(labels[:,nb]==m).sum(2).T for m in range(4)],-1)
assert np.all(counts.sum(-1)==9)
save('votes',counts=counts)
save('audit',y=y,valid=valid,fold=fold)
record('protocol',dict(groups=groups,threshold=6,k=9,folds=5,seed=1619,label_permutations=3,
    scope='POS probe trained on separate roots. Shared pre-existing P and old grammar supervision. No independent sense labels.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
