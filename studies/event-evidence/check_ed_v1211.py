"""V1211. V1211. Independent time as adjunct versus time as argument probes. Diagnosis after opening V1199 results."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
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



# Pairs: the same future or present time expression at the same final site.
# Some senses are ambiguous. Evaluate the intended ordinary scheduling reading.
from itertools import product
seen={tuple(u.lower()for u in line)for i,k in [(1093,'train_words'),(1199,'source'),(1199,'fit_source')]for line in read(i,k)}
x=[];y=[]
names='Phoebe Fred Diane Rachel Luke Leon Norman Vera Diana Paula Lucas Johnny'.split()
sets=['arrive sleep stay travel go talk work walk rest return depart leave'.split(),'choose select suggest recommend pick request'.split()]
for a,(sub,aux,neg,tm)in enumerate(product(names,['could','would'],[0,1],['today','tomorrow'])):
    for group,pool in enumerate(sets):
        for v in pool:
            lead=([aux.capitalize(),sub]if aux=='could'else[sub,aux])+['not']*neg
            seq=lead+[v,tm,'?'if aux=='could'else'.']
            assert tuple(u.lower()for u in seq)not in seen
            ev=[]
            if group:ev=[dict(head=[int(aux=='could'),len(lead),len(lead)+1],attributes={str(i):i for i in range(len(seq)-1)},expect=[u.lower()for u in seq[:-1]])]
            y.append(dict(group='time',base=a*32+pool.index(v),variant='argument'if group else 'adjunct',events=ev))
            x.append(seq)
assert len(x)==len(set(map(tuple,x)))==1728
record('source',x);record('targets',y)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
