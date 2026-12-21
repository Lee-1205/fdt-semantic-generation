"""V1637. Fresh compositions for a final fixed test, no new cases selected from outcomes."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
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
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+2*2**20,('disk',free)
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
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
# Prespecified unfamiliar combinations. No checks of any trained alternative lists.
# Expected values generated independently of decoder morphology and packets.
people=[
 ("stephen","jackie","interview","interviewed","interviewed"),
 ("bobby","kelly","guide","guided","guided"),
 ("eve","joseph","encourage","encouraged","encouraged"),
 ("chris","jill","consult","consulted","consulted"),
 ("charlotte","ryan","phone","phoned","phoned"),
 ("barry","susie","reward","rewarded","rewarded"),
 ("walter","larry","lead","led","led"),
 ("jean","matthew","forget","forgot","forgotten")]
objects=[
 ("stephen","bring","brought","brought","fresh","apple","apples"),
 ("jackie","throw","threw","thrown","round","ball","balls"),
 ("eve","choose","chose","chosen","new","camera","cameras"),
 ("jill","move","moved","moved","wide","table","tables"),
 ("ryan","hold","held","held","plastic","cup","cups"),
 ("barry","sign","signed","signed","long","letter","letters"),
 ("larry","purchase","purchased","purchased","expensive","computer","computers"),
 ("jean","use","used","used","sharp","pencil","pencils")]
rows=[]
for kind,cases in [('noun',objects),('people',people)]:
    for k,b in enumerate(cases):
        for side in range(2):
            if kind=='noun':
                a,base,past,part,m,h,plural=b
                amounts=('','eight','nine')
            else:
                a,h,base,past,part=b
                if side:a,h=h,a
                m='';amounts=('',)
            for c,count in enumerate(amounts):
                for u,date in enumerate(['yesterday','today']):
                    for pas in (0,1):
                        for neg in (0,1):
                            attr=m if not side else ''
                            item=(['the']if kind=='noun' else [])+list(filter(bool,[count,attr,plural if count else h]))
                            if pas:
                                words=item+['were'if count else 'was']+(['not']if neg else [])+[part,'by',a,date]
                            else:words=[a]+(['did','not',base] if neg else [past])+item+[date]
                            rows.append((words,[kind,k,side,c*2+u,pas,neg,a,base,h,attr,count,date,[]]))
for k,(a,h,base,past,part)in enumerate(people):
    for j,sent in enumerate([f'{a} was {part} around {h} today',f'{a} was {part} behind {h} yesterday',
        f'{a} rarely {past} {h} today',f'{a} did not often {base} {h} today',
        f'{a} and {h} might {base} them today',f'{a} knew that {h} {past} them yesterday',
        f'{a} never {past} {h} yesterday',f'{a} {past} {h} and left yesterday']):
        rows.append((sent.split(),['scope',k,j]))
tick()
assert len(rows)==576 and len(set(tuple(x)for x,y in rows))==576
np.random.default_rng(1637).shuffle(rows)
record('source',[x for x,y in rows]);record('labels',[y for x,y in rows])
record('plan',dict(seed=1637,people=128,noun=384,controls=64,independent_names=16,
    cases='new relative to 1572, 1600, 1615, 1622 and 1630 only, presegmented lower case. Cross optional modifier, passive, negation, time, number, reversed people. Unsafe outputs counted. No adaptation to these results.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
