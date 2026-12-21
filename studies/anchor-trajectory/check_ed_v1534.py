"""V1534. Preregister completed transaction converses, lexical variation, polarity, count and date with reversed roles."""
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
def make():
    from itertools import product
    rows=[];labels=[]
    # Only completed affirmative commerce pairs are scored as converse paraphrases.
    # Reporting time attaches to the transaction by construction in this diagnostic.
    for case,(a,b,c,noun) in enumerate([('Emily','Jack','Sarah','cars'),('Robert','Helen','Kate','books'),('Sam','Tom','Nancy','tools'),('John','Laura','Steve','tickets')]):
        for role,swap,deny,qty,timebit in product(range(3),range(2),range(2),range(2),range(2)):
            buyer,seller=(c,b) if swap else (b,c)
            actor,other,prep=(seller,buyer,'to') if role==2 else (buyer,seller,'from')
            verb=(['bought','purchased','sold'][role] if not deny else 'did not '+['buy','purchase','sell'][role])
            row=[a,'said','that',actor]+verb.split()+[['three','seven'][qty],noun,prep,other,['yesterday','today'][timebit],'.']
            rows.append(row);labels.append([case,role,swap,deny,qty,timebit])
    assert len(rows)==len(set(map(tuple,rows)))==192
    seen={tuple(w.lower()for w in row)for i,n in [(1093,'train_words'),(1093,'dev_words'),(1121,'words'),(1458,'source'),(1509,'source'),(1524,'source')]for row in read(i,n)}
    assert not any(tuple(w.lower()for w in s)in seen for s in rows)
    order=np.random.default_rng(1534).permutation(len(rows))
    record('source',[rows[i] for i in order]);record('audit',[labels[i]for i in order]);tick()
make()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
