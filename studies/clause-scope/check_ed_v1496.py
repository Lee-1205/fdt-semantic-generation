"""V1496. Freeze nonrepeated clause challenge with one mid-sentence changed property and reversed actor pairs."""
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
    assert free>105*2**30+3*2**20,('disk',free)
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
def build_cases():
    from itertools import product
    axes=['street quiet','store busy','wind strong','day short','lake deep','sea rough','water cold','hall full','office empty','air warm','trip long','road wet','sky clear','train late','line slow','light green','school safe','sun bright','storm bad','ship fast','room dark','night cold','city quiet','forest dark','weather hot','door open','line long','day bright','station busy','road clear','street empty','coffee hot','wind cold','water deep']
    groups=[];audit=[]
    for actor,other,item in [('farmer','trader','money'),('artist','singer','car'),('client','engineer','file'),('mother','father','phone')]:
        for shift,denial,size,edit in product(range(2),range(2),(1,4,8,12,16),range(2)):
            p,q=(actor,other)if not shift else(other,actor)
            phrases=[]
            for j in range(size):
                first=axes[j*2].split();second=axes[j*2+1].split()
                if j==size//2 and edit:first[1]='safe'
                if j==size//2 and edit and axes[j*2].endswith('safe'):first[1]='quiet'
                intro=['while','although','because'][j%3]
                phrases+=f'{intro} the {first[0]} was {first[1]} and the {second[0]} was {second[1]} ,'.split()
            line=['The',p,'said','that']+phrases+['the',q]+('did not need' if denial else 'needed').split()+['the',item,'.']
            groups.append(line);audit.append([size,shift,denial,edit])
    seen=set(tuple(x.lower() for x in row)for lines in [read(1093,'train_words'),read(1093,'dev_words'),read(1121,'words'),read(1458,'source'),read(1477,'source'),read(1490,'source')]for row in lines)
    assert len(groups)==len(set(map(tuple,groups)))==160 and max(map(len,groups))<=200
    assert not any(tuple(w.lower() for w in row)in seen for row in groups)
    for k in range(0,len(groups),2):assert sum(a!=b for a,b in zip(groups[k],groups[k+1],strict=True))==1
    record('source',groups);record('audit',audit)
    record('order',np.random.default_rng(1496).permutation(len(groups)).tolist());tick()
build_cases()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
