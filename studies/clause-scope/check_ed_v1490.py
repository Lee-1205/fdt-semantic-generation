"""V1490. Isolated noun phrase name, compare exact source and audit hashes, lock three workers."""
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
def build_control():
    from itertools import product
    dataset=[];conditions=[]
    def put(f,src,goal,tail=''):
        row=(src+' '+goal+' '+tail).split()+['.'];row[0]=row[0].title()
        dataset.append(row);conditions.append([f,len(src.split()),len(goal.split())])
    for a,b,verb,obj,whom in [('lawyer','judge','offer','jobs','her'),('coach','player','give','points','you'),
        ('owner','customer','send','letters','him'),('parent','child','promise','dollars','me')]:
        for flip,pol,num,threshold in product(range(2),repeat=4):
            l,r=(b,a)if flip else(a,b)
            middle='would not'if pol else 'would'
            noun_phrase=('nearly'if threshold else 'about')+' '+('four'if num else 'seven')+' '+obj
            src=f'the {l} knew that the {r} {middle} {verb}'
            put('transfer',src,whom+' '+noun_phrase,'tonight')
            put('single',src,noun_phrase,'tonight')
            put('recipient_only',src,whom+' the '+obj,('today'if threshold else 'tomorrow')if num else ('tonight'if threshold else ''))
            # Test short natural contrasts outside the training constructions.
            src=f'the {l} heard that the {r} {middle}'
            put('spatial',src+' take',whom,('over' if threshold else 'under')+' '+('four'if num else 'seven')+' bridges')
            put('duration',src+' watch',whom,('for'if threshold else 'over')+' '+('four'if num else 'seven')+' days')
    # Intervening independent clauses challenge event attachment across long distances.
    for d in (0,2,5,10):
        for a,b in [('guide','visitor'),('officer','soldier')]:
            for flip,pol in product(range(2),repeat=2):
                left,right=(a,b) if not flip else (b,a)
                start='the '+left+' said that'
                filler=' while the shop was open and the bus was late , '*d
                put('gap_'+str(d),start+filler+' the '+right+(' did not need'if pol else ' needed'),'the key')
    # Duplicate control sentences stay grouped only once.
    seq=[];audit=[];seen=set()
    for b,c in zip(dataset,conditions):
        if tuple(b)in seen:continue
        seen.add(tuple(b));seq.append(b);audit.append(c)
    assert len(seq)==352 and max(map(len,seq))<=160
    prior=set(tuple(w.lower()for w in row)for data in [read(1093,'train_words'),read(1093,'dev_words'),read(1121,'words'),read(1458,'source'),read(1477,'source')]for row in data)
    assert not any(tuple(w.lower()for w in row)in prior for row in seq)
    record('source',seq);record('audit',audit)
    record('order',np.random.default_rng(1486).permutation(len(seq)).tolist());tick()
build_control()
for key in ('audit','source'):
    assert sha(root/(key+'.json'))==sha(loc(1486,key+'.json'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
