"""V1503. Verify document filter retention on earlier role and length controls, no new neural passes."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==7 and plan['solve_cap']==0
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
from verifier_ed_v1501 import risk
from link_ed_v1463 import Evidence,design,route
from event_ed_v1115 import states
from parenthesis_ed_v1494 import segment
from web_ed_v1113 import encode
from collections import Counter
cls=read(1144,'classes')
g=read(1094,'grammar')
index={w:i for i,w in enumerate(read(1096,'roots'))}
fit=dict(load(1463,'fit'));gate=dict(load(1501,'fit'));B=load(1113,'bank')['B']
q=dict(load(1096,'model'));stats={}
def marker_support():
    words=[w.lower()for b in read(1093,'train_words')for w in b]
    t=load(1144,'train')['target'];o=load(1113,'train')['o'];s=np.repeat(np.arange(len(o)-1),np.diff(o))
    rel=np.asarray(cls['rel'])[t[:,3]];h=o[s]+t[:,2]
    hist=Counter(words[i] for i in np.flatnonzero((rel=='mark')&(rel[h]=='advcl')))
    return sorted(w for w,n in hist.items()if n>=10)
marks=marker_support()
for i,j,k in [(1477,1478,0),(1490,1491,1494),(1496,1497,1498)]:
    tick()
    lines=read(i,'source');a=Evidence(dict(load(j,'panel')),cls)
    if k:
        lines,info=segment(lines,a,g,marks)
        a=Evidence(dict(load(k,'panel_view')),cls)
    z=encode(lines,g,q,index,guard)
    U=states(z,B,guard)
    assert np.array_equal(a.o,z['o'])and np.array_equal(a.g,z['g'])
    tr=route(a,design(a,U['P'],fit['M']),fit)
    score=risk(a,tr,U['P'],fit['M'])@gate['coef']
    assert len(score)==len(lines)and (tr['score']>=fit['cut']).all()
    assert np.array_equal(a.s[tr['rows'][:,2]],np.arange(len(lines)))
    tick();save(str(i),score=score,keep=score>=gate['cut'])
    stats[str(i)]=dict(initial=len(score),after=int((score>=gate['cut']).sum()))
record('report',stats)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
