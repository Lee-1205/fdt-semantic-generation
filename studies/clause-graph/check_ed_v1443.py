"""V1443. Transfer with new verb forms, new participants, within-batch neighbour control."""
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
pools=[read(1093,'train_words'),read(1199,'fit_source'),read(1093,'dev_words'),read(1121,'words')]+[read(i,'source')for i in [1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279,1286,1291,1296,1300,1303,1308,1311,1322,1330,1333,1338,1365,1381,1389,1411]]
pools.append(read(1420,'source'))
pools.append(read(1424,'source'))
pools.append(read(1434,'source'))
seen={v.lower()for p in pools for s in p for v in s};roots=set(read(1096,'roots'))
names=['Carey','Clarke','Franco','Frost']
objects=['clarinet','canary','iguana','magpie']
assert all(w.lower() in roots-seen for w in names+objects)
# New verb/marker combinations and modal operators. Freeze before first forward.
source=[];ref=[]
for i in range(4):
    for verb,m in [('hear','that'),('learn','how'),('see','whether'),('remember','why')]:
        for aux in ('does','should','may'):
            for role in range(2):
                a,b=names[i],names[(i+1)%4]
                if role:a,b=b,a
                for ma in range(2):
                    for ch in range(2):
                        first=[a,aux]+['not']*ma+[verb,m]
                        second=[b,'can']+['not']*ch+['find','the',objects[i]]
                        source.append(first+second+['.'])
                        ref.append(dict(condition=aux,op=m,root=verb,child_neg=ch,matrix_neg=ma,
                                        events=[[len(first),len(first)+len(second)-3,len(first)+len(second)-1]],direction=role))
assert len(source)==len(set(map(tuple,source)))==384
assert not set(map(tuple,source)).intersection(tuple(s)for p in pools for s in p)
# Same rows in a different order. Adjacent documents in the batch cannot be evidence for each other.
perm=np.random.default_rng(1443).permutation(len(source))
assert (np.diff(perm)==1).sum()<12
perm=np.r_[np.arange(384),perm]
source=[source[i] for i in perm]
ref=[dict(ref[i],original=int(i))for i in perm]
tick(2);record('source',source);record('reference',ref)
record('design',dict(pools=len(pools),names=names,objects=objects,rows=len(source),tokens=sum(map(len,source)),
    score='One complete parent and one child triple. Lowercase all except terminal punctuation. Four signed pairs per base case must all be correct. No missing rows dropped. Count spillover with negation interventions.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
