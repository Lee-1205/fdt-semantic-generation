"""V1698. Verb semantic mixtures and disjoint-root transfer"""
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
    assert free>82*2**30+512*2**20+66*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==32 and plan['solve_cap']==5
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
# Fixed role-independent specialization. No authored documents, QA pairs or answer labels used.
from collections import Counter,defaultdict
from components_ed_v1096 import unit
lex=read(1096,'roots');idx={w:i for i,w in enumerate(lex)}
m=read(942,'translation')
allow=defaultdict(set)
for k,ids in m.items():
    w=k.split('%')[0]
    if '%2:' in k and w in idx:allow[ids[0]].add(idx[w])
train=dict(load(1087,'train'))
addr=load(1096,'model')['address']
root_id=addr[train['x'][train['at']]]
V=load(1528,'vectors')['prior']
rows=Counter()
for j,(r,h,src)in enumerate(zip(root_id,train['h'],train['src'])):
    if j%50000==0:tick()
    if src<2 and h in allow and r in allow[h]:rows[int(r),int(h)]+=1
assert sum(rows.values())==90153
r,h,c=np.array([(r,h,c) for (r,h),c in sorted(rows.items())]).T
keys,ii=np.unique(r,return_inverse=True);ids,jj=np.unique(h,return_inverse=True)
ii=ii.ravel();jj=jj.ravel()
# A semantic prototype is the frequency-smoothed mixture of shared random directions.
# No sense or lexeme identifiers in the output embedding. Permute directions while
# preserving the number of observations, or sever ALL between-verb ties.
rng=np.random.default_rng(1698)
D=unit(rng.normal(size=(len(ids),512)).astype('f'))
def mix(vec,weights):
    y=np.zeros((len(keys),512),'f')
    np.add.at(y,ii,vec*weights[:,None])
    return unit(y)
target=mix(D[jj],c.astype('f')**.25)
independent=mix(unit(rng.normal(size=(len(jj),512)).astype('f')),c.astype('f')**.25)
shuffled=target[rng.permutation(len(target))]
tick()
assert len(keys)==2905 and np.isfinite(target).all()
# Fit a smooth mapping on the prior. Each predicted row is excluded with its own fold.
fold=np.array([int(hashlib.sha256(('V1698:'+w).encode()).hexdigest(),16)%5 for w in lex])
transfer=np.zeros((len(lex),512),'f')
coverage=[]
for k in range(5):
    tr=fold[keys]!=k;test=np.flatnonzero(fold==k);seen=keys[tr]
    assert len(np.intersect1d(test,seen))==0
    X=V[seen].astype('d');W=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.5,X.T@target[tr])
    tick(1,1)
    transfer[test]=unit((V[test]@W).astype('f'));coverage.append([int(tr.sum()),len(test)])
# A side arm that uses one consistent projection per test pair is calculated separately.
pro=unit(V[keys])
assert len(set(x.tobytes() for x in pro))==len(keys)
save('semantic',key=V[keys],direction=target,null=independent,perm=shuffled)
save('transfer',P=V,pred=transfer,fold=fold)
save('proof',keys=keys,root=r,h=h,c=c)
record('protocol',dict(sources=['past supervised tokens','training gloss examples'],pairs=len(r),roots=len(keys),
    senses=len(ids),uses=sum(rows.values()),coverage=coverage,coordinates=512,seed=1698))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
