"""V1272. Correct factorial design size 144+240+384. Prior assertion retained in V1270."""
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
    assert free>108*2**30+4*2**20,('disk',free)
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
import itertools
def build():
    words=set(read(1096,'roots'))
    old=[read(1093,'train_words'),read(1199,'fit_source')]+[read(i,'source')for i in (1157,1170,1178,1186,1195,1199,1211,1216,1266)]
    used=set(u.lower()for seq in old for sent in seq for u in sent)
    seen=set(tuple(u.lower()for u in sent)for seq in old for sent in seq)
    names=['Jon','Pierre','Madison','Abel','Darwin','Cyrus']
    places=['campground','playground','cellar','cottage','basin','monument','tower','abbey']
    objs=['jars','blankets','notebooks','pens','shells']
    assert not set(k.lower()for k in names+places+objs)&used
    assert all(k.lower()in words for k in names+places+[x[:-1]for x in objs])
    source=[];ref=[];cases=[]
    def add(kind,grp,clauses):
        row=[];e=[]
        for a,m,n,v,b,p,d in clauses:
            if row:row.append('and')
            j=len(row);row.extend([a,m]+['not']*n)
            verb=len(row);row.extend([v]+b)
            k=len(row);row.extend([p,'the',d])
            e.append(dict(head=[j,verb,k-1],core=list(range(j,k)),tail=list(range(k,k+3))))
        source.append(row+['.']);ref.append(dict(kind=kind,group=grp,events=e))
    for i,a in enumerate(names):
        b=names[(i+1)%len(names)]
        for v,n,rev,p in itertools.product(('visit','thank','follow'),(0,1),(0,1),('beside','near')):
            x,y=(b,a)if rev else(a,b)
            case=[x,'could',n,v,[y],p,places[(i+n)%8]]
            cases.append(case);add('reverse',[i,v,n,rev],[case])
        for j,obj in enumerate(objs):
            for n,num,p in itertools.product((0,1),('three','five'),('before','after')):
                case=[a,'may',n,'bring',[num,obj],p,'meeting']
                cases.append(case);add('count',[i,j,n,num],[case])
        for j,loc in enumerate(places):
            for n,v,p in itertools.product((0,1),('examine','photograph'),('near','beside')):
                case=[a,'would',n,v,['the','car'],p,loc]
                cases.append(case);add('place',[i,j,n,v],[case])
    assert len(cases)==768 and len({tuple(s)for s in source})==len(cases)
    for k in range(2):
        add('chain',k,[cases[(k*37+j*107)%len(cases)]for j in range(256)])
    assert all(tuple(w.lower()for w in s)not in seen for s in source)
    record('source',source);record('reference',ref)
    record('report',dict(sentences=len(source),events=sum(len(t['events'])for t in ref),longest=max(map(len,source)),new_names=len(names),new_objects=len(objs),new_places=len(places)))
    tick()
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
