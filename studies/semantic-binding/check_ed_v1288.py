"""V1288. Derive present relative realization statistics on the original web training partition only."""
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
    assert free>108*2**30+1*2**20,('disk',free)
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
from collections import Counter,defaultdict
rows=load(1144,'train')['target']
cl=read(1144,'classes')
z=load(1113,'train');o=z['o']
tags=np.asarray(read(1094,'grammar')['tags'])[z['g']]
rel=np.asarray(cl['rel'])[rows[:,3]];pos=np.asarray(cl['pos'])[rows[:,4]]
words=[x.lower()for line in read(1093,'train_words')for x in line]
assert o[-1]==len(words)==len(rel)
counts=defaultdict(Counter)
for l,r in zip(o,o[1:]):
    if l%100==0:guard()
    child=defaultdict(list)
    for j in range(l,r):
        if rows[j,2]>=0:child[l+rows[j,2]].append(j)
    for h in range(l,r):
        v=l+rows[h,2]
        pp=[p for p in child[h] if rel[p]=='case' and p<h]
        subs=[a for a in child[v]if rel[a]=='nsubj']
        if rel[h]=='obl' and pp and subs and h<v:
            for a in subs:
                if h<a:
                    counts['initial'][' '.join(k for _,k in sorted([(h,'phrase'),(v,'core')]))]+=1
                    counts['break']['comma' if h+1<a and words[h+1]==',' else 'other']+=1
        if rel[h]!='acl:relcl' or v<l:continue
        for a in child[h]:
            if rel[a]!='nsubj' or tags[a]!='WP' or a<=v:continue
            for c in child[h]:
                if rel[c]!='cop' or tags[c]not in ('VBZ','VBP') or not words[c].isalpha():continue
                counts['singular' if tags[c]=='VBZ'else'plural'][words[c]]+=1
                counts['relative'][words[a]]+=1
                counts['order'][' '.join(k for _,k in sorted([(v,'core'),(a,'relative'),(c,'cop'),(h,'phrase')]))]+=1
                counts['complement']['with_case' if pp else 'other']+=1
tick()
rules={k:t.most_common()[0][0] for k,t in counts.items()}
assert {'order','initial','singular','plural','relative'}<=rules.keys()
record('rules',rules)
record('report',dict(training_positions=int(o[-1]),sentences=len(o)-1,counts=counts))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
