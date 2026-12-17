"""V1355. Isolate document boundaries without passing annotations or words to inference and verify disjoint retained document IDs."""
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
    assert free>105*2**30+2*2**20,('disk',free)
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
tick()
s=read(900,'scoring')['test'];m=read(900,'keys')
ids={w:i for i,w in enumerate(m['vocab'])}
f=load(900,'split');o=f['offsets'][32229:];o=o-o[0]
doc=np.asarray([i for _,_,i,j in s],'i')
x=np.array([ids.get(w,1)for row,_,_,_ in s for w in row])
assert len(doc)==6609 and len(x)==o[-1]==153559
assert np.array_equal(np.diff(o),[len(row)for row,_,_,_ in s])
assert np.array_equal(x,load(1100,'dev_audit')['surface'])
assert (doc[1:]>=doc[:-1]).all() and np.unique(doc).size==66
old=load(1354,'boundaries')['doc']
assert not set(doc)&set(old) and np.unique(np.r_[doc,old]).size==352
assert all(int(hashlib.sha256(('899:'+m['documents'][d]).encode()).hexdigest(),16)%5==0 for d in set(doc))
# Sentences are adjacent in the filtered stream, not necessarily in the original.
name=np.r_[True,doc[1:]!=doc[:-1]]
order=np.array([j for _,_,_,j in s])
assert (np.diff(order)[~name[1:]]>0).all()
tick()
save('boundaries',o=o,doc=doc)
record('summary',dict(documents=int(np.unique(doc).size),sentences=len(doc),positions=len(x),nonadjacent=int((np.diff(order)[~name[1:]]>1).sum())))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
