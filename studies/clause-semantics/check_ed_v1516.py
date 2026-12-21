"""V1516. New paired names, object, date, quantity, past polarity and independent subordinate edits, up to 186 tokens."""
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
    assert free>105*2**30+5*2**20,('disk',free)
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
from itertools import product
def build():
    axes=['street quiet','store busy','wind strong','day short','lake deep','sea rough','water cold','hall full','office empty','air warm','trip long','road wet','sky clear','train late','line slow','light green','school safe','sun bright','storm bad','ship fast','room dark','night cold','city quiet','forest dark','weather hot','door open','line long','day bright','station busy','road clear','street empty','coffee hot','wind cold','water deep']
    prior={tuple(w.lower()for w in s)for i,n in [(1093,'train_words'),(1093,'dev_words'),(1121,'words'),(1458,'source'),(1509,'source'),(1509,'contrast'),(1496,'source'),(1490,'source'),(1477,'source')]for s in read(i,n)}
    rows=[];truth=[]
    for block,(p,q,goods) in enumerate([('Laura','Peter','jackets'),('Karen','Simon','tools'),('Helen','George','packets'),('Nancy','Greg','bags')]):
        for span,change,swap,deny,amt,when in product([0,5,16],range(2),range(2),range(2),range(2),range(2)):
            if not span and change:continue
            left,right=(q,p)if swap else(p,q)
            gap=[]
            for j in range(span):
                x=axes[(j*2+block)%len(axes)].split();y=axes[(j*2+block+1)%len(axes)].split()
                if change and j==span//2:x[1]='red' if x[1]!='red' else 'green'
                op=['because','although','while'][(j+block)%3]
                gap+=f'{op} the {x[0]} was {x[1]} and the {y[0]} was {y[1]} ,'.split()
            verb='did not receive' if deny else 'received'
            number='seven' if amt else 'three';timeword='today' if when else 'yesterday'
            lead=['said','believed','reported','thought'][block]
            row=[left,lead,'that']+gap+[right]+verb.split()+[number,goods,timeword,'.']
            assert tuple(w.lower()for w in row)not in prior
            rows.append(row);truth.append([block,span,change,swap,deny,amt,when])
    assert len(rows)==len(set(map(tuple,rows)))==320 and max(map(len,rows))<=200
    record('source',rows);record('audit',truth)
    record('order',np.random.default_rng(1516).permutation(len(rows)).tolist())
    tick()
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
