"""V1531. Evaluate semantic discrimination using dictionary contrasts outside inference. No optimization or pair labels in E or D."""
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
    assert free>105*2**30+4*2**20,('disk',free)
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
# Post-hoc evaluation only. No new fitting on pairs. Compare each root with a co-synset
# neighbor, a related but contrasting antonym, and a matched-frequency distractor.
from itertools import combinations
import zipfile
f=loc(898,'wordnet31.zip')
assert sha(f)=='2a9e7da7d0c17ad875e4171a4d28ae17ab6969c7d67f1cf0f59d65c66d0fdd37'
roots=read(1096,'roots');ids={w:i for i,w in enumerate(roots)}
freq=np.floor(np.log2(load(1096,'model')['counts']))
from collections import defaultdict
def evaluate(part):
    data={};opposed=[];friends=defaultdict(set);foes=defaultdict(set)
    with zipfile.ZipFile(f)as z,z.open('wordnet31/data.'+part) as inp:
        for line in inp:
            if not line[:1].isdigit():continue
            words=line.split(b'|',1)[0].decode().split()
            n=int(words[3],16)
            entries=[ids.get(w.split('(')[0].lower(),-1)for w in words[4:4+2*n:2]]
            if max(entries)<0:continue
            data[words[0]]=entries
            for j,k in combinations(sorted(set(entries)-{-1}),2):
                friends[j].add(k);friends[k].add(j)
            off=4+2*n
            for i in range(off+1,off+1+4*int(words[off]),4):
                if words[i]!='!':continue
                loc1=int(words[i+3][:2],16);loc2=int(words[i+3][2:],16)
                if loc1 and loc2 and entries[loc1-1]>=0:opposed.append((entries[loc1-1],words[i+1],loc2-1))
    tick()
    for j,adr,k in opposed:
        if adr not in data:continue
        u=data[adr][k]
        if u>=0 and u!=j:foes[j].add(u);foes[u].add(j)
    all_ids=sorted(set(j for row in data.values()for j in row if j>=0))
    vals=defaultdict(list)
    for k in all_ids:vals[int(freq[k])].append(k)
    trials=[];rng=np.random.default_rng(1531)
    def clean(j,k):
        a,b=roots[j],roots[k]
        return a[:3]!=b[:3] and a not in b and b not in a
    for j in sorted(set(friends)&set(foes)):
        for p in sorted(friends[j]-foes[j]):
            if not clean(j,p):continue
            for n in sorted(foes[j]-friends[j]):
                if not clean(j,n):continue
                choices=[r for r in vals[int(freq[n])] if clean(j,r)and r not in friends[j] and r not in foes[j]]
                if choices:trials.append([j,p,n,int(rng.choice(choices))])
    assert trials
    return np.asarray(trials,'i')
for part in ('verb','noun','adj'):
    save(part,tests=evaluate(part))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
