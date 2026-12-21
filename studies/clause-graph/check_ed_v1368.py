"""V1368. Reference-only audit of 3584 annotated predicates. Preserve initial some-offset bug and predictions."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1 and plan['solve_cap']==0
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
from collections import Counter
x=read(1365,'source');ref=read(1365,'reference')
assert len(x)==len(ref)==1540
edits=Counter();cases=Counter()
for n,(line,row) in enumerate(zip(x,ref)):
    if n%100==0:guard()
    label=row['group'][0];covered=set()
    for j,b in enumerate(row['events']):
        pos=b['core'];w=[line[k] for k in pos]
        assert pos==list(range(pos[0],pos[-1]+1)) and not covered.intersection(pos)
        covered.update(pos)
        assert w[0].istitle()
        if w[1]=='did':
            assert w[2]=='not' and w[3]in ('help','visit','greet','warn') and len(w)==5
            v=3
        else:
            v=1
            if w[2] in ('some','six','seven'):
                assert len(w)==4 and w[1]in ('played','caught','raised','drew','counted')
            else:
                assert len(w)==3 and w[1]in ('helped','visited','greeted','warned')
        expected=[pos[0],pos[v],pos[-1]]
        if b['head']!=expected:
            assert label=='local' and w[2]=='some' and b['head'][1]==pos[2]
            edits[label]+=1;b['head']=expected
    for j,(a,b,site,key)in enumerate(row['edges']):
        assert line[site]==key and site not in covered and a==2*j and b==a+1
        assert row['events'][a]['core'][-1]==site-1 and row['events'][b]['core'][0]==site+1
        covered.add(site)
    assert all(line[k]in ('and','.')for k in range(len(line)) if k not in covered)
    cases[label]+=len(row['edges'])
assert edits==dict(local=512)
tick()
record('reference',ref);record('summary',dict(changed=edits,links=cases,source=sha(loc(1365,'source.json')),old=sha(loc(1365,'reference.json'))))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
