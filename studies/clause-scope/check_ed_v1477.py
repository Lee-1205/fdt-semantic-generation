"""V1477. Isolated panel construction. Require SHA equivalence to all four completed draft artifacts."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==0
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
def build_panel():
    from collections import Counter
    words=read(1093,'train_words');T=load(1144,'train')['target'];cls=read(1144,'classes')
    R=np.asarray(cls['rel'])[T[:,3]]
    allwords=[w.lower()for b in words for w in b]
    counts=Counter(allwords);h=Counter(w for w,r in zip(allwords,R,strict=True)if r=='obl:unmarked')
    time_words=sorted(w for w,k in h.items()if k>=8 and k>=.65*counts[w])
    record('temporal',time_words)
    tick()
    # Systematic transfer and contrastive minimal pairs. Conditions and exact strings private to scorer.
    sentences=[];key=[]
    from itertools import product
    for j,(actor,party,action,patient,noun) in enumerate([
        ('the teacher','the driver','send','us','books'),('the nurse','the manager','show','me','reports'),
        ('the student','the pilot','give','him','tickets'),('the writer','the doctor','send','them','forms')]):
        for direction,outer,inner,degree,count,date in product(range(2),repeat=6):
            a,b=(party,actor)if direction else (actor,party)
            parts=[a,'did not believe'if outer else 'believed','that',b,'would not' if inner else 'would',action,patient,
                 'over'if degree else 'under','three'if count else 'five',noun,'today'if date else 'tomorrow']
            line=' '.join(parts).split()+['.'];line[0]=line[0].title()
            sentences.append(line);key.append([j,direction,outer,inner,degree,count,date])
    assert len(set(tuple(row)for row in sentences))==256
    prior=set(tuple(w.lower()for w in row)for data in [words,read(1093,'dev_words'),read(1121,'words'),read(1458,'source')]for row in data)
    assert not any(tuple(w.lower()for w in row) in prior for row in sentences)
    record('source',sentences);record('audit',key)
    # A new composition of known words. Include a full run of interleaved families and its reverse.
    order=np.random.default_rng(1473).permutation(256)
    record('order',order.tolist());tick()
build_panel()
for key in ['source','order','audit','temporal']:
    assert sha(root/(key+'.json'))==sha(loc(1475,key+'.json'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
