"""V1405. Decompose otherwise absent role values into common fuzzy vectors and inflection. No token ids or spelling in packet."""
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
    assert free>105*2**30+18*2**20,('disk',free)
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
from family_ed_v1405 import parts,setup
from residual_ed_v1165 import project
g=read(1094,'grammar');roots=read(1096,'roots');index={w:i for i,w in enumerate(roots)}
tools=setup(g,read(1119,'spell'))
B=load(1113,'bank')['B'];codes=dict(load(1165,'codes'))
assert B.shape==(1024,192) and codes['address'].shape==(len(index),24)
def run(name,lines):
    w=[v.lower()for q in lines for v in q]
    a=dict(load(1403,name+'_audit'));z=dict(load(1403,name+'_semantic'))
    empty=(~z['P'][:,:192].any(1))&(~z['backup'].any(1))
    mark=np.zeros(len(empty),'i2')
    vec=np.zeros((len(empty),2,192),'f')
    ids=[];dst=[]
    for j in np.flatnonzero(empty):
        t=g['tags'][z['P'][j,192:241].argmax()]
        p=parts(w[a['site'][j]],t,g,index,tools)
        if not p:continue
        left,right,tag=p
        for k,unit in enumerate([left,right]):
            if unit:
                ids.append(index[unit]);dst.append(2*j+k)
        mark[j]=g['tags'].index(tag)
    tick()
    if ids:vec.reshape(-1,192)[dst]=project(codes['address'][ids],codes['mass'][ids],B,guard)
    assert not vec[~empty].any()and np.isfinite(vec).all()
    save(name+'_components',vec=vec,mark=mark)
    return dict(empty=int(empty.sum()),resolved=int((mark>0).sum()),compound=int(vec[:,0].any(1).sum()))
record('summary',dict(dev=run('dev',read(1093,'dev_words')),transfer=run('transfer',read(1121,'words'))))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')