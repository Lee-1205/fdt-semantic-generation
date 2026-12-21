"""V1552. Induce predicate argument summaries in the frozen fuzzy basis, with random control."""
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
    assert free>105*2**30+39*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==4 and plan['solve_cap']==0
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
def pack_numeric(name,**kw):
    guard()
    # Upper bound on the uncompressed size plus header per attribute before writing.
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + sum(v.nbytes+2048 for v in kw.values()) + 2**18 < plan['output_mib']*2**20
    with (root/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
save=pack_numeric

from components_ed_v1096 import unit
def estimate():
    # Fuzzy summaries of argument distributions. No external semantic classes.
    q=dict(load(1551,'profiles'))
    P=load(1528,'vectors')['prior']
    n=len(P);i=q['a'];j=q['b'];w=q['val']
    ids=q['ids'];m=len(ids);ind=np.zeros(n,'i');ind[ids]=np.arange(m)
    count=np.bincount(i,minlength=n);sub=ids[(count[ids]>=5)&(q['ways'][ids].sum(1)>=3)]
    assert np.isin(i,ids).all()
    rng=np.random.default_rng(1552)
    def construct(bank):
        vec=np.zeros((n,bank.shape[1]),'f')
        X=bank-np.mean(bank,0)
        for a in range(0,len(i),1024):
            guard()
            k=slice(a,a+1024)
            np.add.at(vec,i[k],w[k,None]*X[j[k]])
        return unit(vec)
    pred=construct(P);tick()
    orthogonal=construct(rng.standard_normal((n,256),dtype='f'));tick()
    # Compare an exact sparse overlap offline without sending object keys to the renderer.
    idx=np.full(n,-1,'i');idx[sub]=np.arange(len(sub));active=idx[i]>=0
    full=np.zeros((len(sub),n),'f');full[idx[i[active]],j[active]]=w[active]
    full=unit(full)
    sparse=full@full.T
    evidence=q['ways'].astype('f')
    tendency=(evidence[:,0]-evidence[:,1])/(evidence.sum(1)+2)
    # A lexical direction confidence, never a label about a specific sentence.
    tick()
    save('channels',prior=pred,random=orthogonal,direction=tendency,support=count,
          active=sub,sparse=sparse)
    record('report',dict(eligible=len(sub),vectors=int((count>0).sum()),dimension=P.shape[1]))
estimate()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
