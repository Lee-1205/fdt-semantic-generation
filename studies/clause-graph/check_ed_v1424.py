"""V1424. Crossed matrix and embedded polarity. Separate source and scoring keys."""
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
seen={v.lower()for p in pools for s in p for v in s};roots=set(read(1096,'roots'))
names=['Nightingale','Marx','Nietzsche','Gorbachev']
objects=['baboon','bookcase','blackbird','yacht']
assert all(x.lower()in roots-seen for x in names+objects)
source=[];ref=[]
# Full crossing of four verbs, three complement markers, matrix emphasis/negation,
# embedded negation, two participant orientations and four argument rotations.
for i in range(4):
    for lemma,past in [('ask','asked'),('know','knew'),('explain','explained'),('remember','remembered')]:
        for m in ('whether','how','why'):
            for form,v in enumerate([[past],['did',lemma],['did','not',lemma]]):
                for neg in range(2):
                    for rev in range(2):
                        a,b=names[i],names[(i+1)%4]
                        if rev:a,b=b,a
                        c=[b,'would']+(['not'] if neg else [])+['find','the',objects[i]]
                        seq=[a]+v+[m]+c
                        source.append(seq+['.'])
                        ref.append(dict(condition=['finite','emphasis','negative'][form],op=m,root=lemma,child_neg=neg,
                                        events=[[len(seq)-len(c),len(seq)-3,len(seq)-1]],direction=rev))
assert len(source)==len(set(map(tuple,source)))==576
assert not set(map(tuple,source)).intersection(tuple(s)for p in pools for s in p)
tick(2);record('source',source);record('reference',ref)
record('design',dict(pools=len(pools),names=names,objects=objects,rows=len(source),tokens=sum(map(len,source)),
    score='One edge and one child triple. Exact lowercased all words except terminal punctuation. Count missing events as wrong. Score all four signed variants per orientation. Report development and prospective scores separately.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
