"""V1587. Hold repeated prior packets fixed across all reassignment tests."""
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>102*2**30+512*2**20+10*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==60 and plan['solve_cap']==0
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

# Store a numeric neighborhood graph only. Equal nonempty prior packets get
# the same address. No labels, string IDs, sense judgments or quartet index.
from read_ed_v1102 import unit
def graph():
    z=load(1100,'dev');p=z['p'];w=z['pw'];g=z['mark']
    D=load(1113,'bank')['B'];o=load(1355,'boundaries')['o']
    key=np.column_stack((p,w.view('<i2'))).astype('<i2').view('V96').ravel()
    uniq,at,m,c=np.unique(key,return_index=True,return_inverse=True,return_counts=True)
    m=m.ravel().astype('i')
    empty=np.flatnonzero(~w[at].any(1));assert len(empty)==1
    h=empty.item()
    count=np.zeros((len(c),9),int)
    np.add.at(count,(m,g),1)
    bucket=9*np.floor(np.log2(c)).astype('i')+count.argmax(1)
    bucket[h]=-1
    basis=np.zeros((len(c),96),'f');T=unit(D[:,:96])
    for j in range(0,len(c),512):
        tick();v=at[j:j+512]
        basis[j:j+len(v)]=unit(np.einsum('nk,nkd->nd',w[v].astype('f'),T[p[v]]))
    assert not basis[h].any()
    s=np.repeat(np.arange(len(o)-1),np.diff(o))
    near=np.full((len(p),2,5),h,'i')
    ix=np.arange(len(m))
    for k in range(1,6):
        for side,sign in enumerate([-1,1]):
            tick();x=ix+sign*k
            live=np.flatnonzero((x>=o[s])&(x<o[s+1]))
            u=live[m[live]!=m[x[live]]]
            near[u,side,k-1]=m[x[u]]
    idx=load('915b','contrasts')['index']-24348
    save('graph',near=near[idx],basis=basis,empty=empty,bucket=bucket,positions=idx)
    record('policy',dict(seeds=199,seed=1587,addresses=len(c),all=len(m),stream='numeric packet only',
        measure='For each spelling compare actual neighbors with a reassignment of complete vectors among distinct prior packets in the same log-frequency and modal-mark bucket. Hold repetition, order, distance, exact packet identity and zero padding fixed. Second control removes all packets recurring between any two contexts before comparison. Post-hoc development tests.'))
graph()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
