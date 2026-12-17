"""V1296. Prospective test after modal and nominal fixes. New roots and previously unused counts in this probe."""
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
old=[read(1093,'train_words'),read(1199,'fit_source')]+[read(i,'source')for i in (1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279)]
seen={u.lower()for panel in old for row in panel for u in row}
allprior={tuple(x.lower()for x in row)for panel in old for row in panel}
roots=set(read(1096,'roots'))
seen.update(x.lower()for l in read(1286,'source') for x in l)
seen.update(x.lower()for l in read(1291,'source')for x in l)
people='Cleveland Denver Jefferson Mozart Lenin Einstein Finn Holland'.split()
occ='physicist novelist explorer sociologist psychologist athlete archaeologist playwright astronomer pianist wrestler geologist'.split()
places='supermarket monastery orchard'.split()
verbs='observe protect contact follow'.split()
preps='in behind at near outside beside'.split()
modal='may should could might'.split()
numbers='six seven eight nine'.split()
assert {x.lower()for x in people+occ+places}<=roots-seen
assert set(verbs+preps+modal+numbers)<=roots
S=[];G=[]
for i,sub in enumerate(people):
    for j,noun in enumerate(occ):
        for k in range(2):
            for pl in (0,1):
                for neg in (0,1):
                    q=2*k+j+i
                    v=verbs[q%4]
                    site=places[(i+2*j+k)%3]
                    pre=preps[(3*i+j+2*k)%6]
                    loc=[pre,'the',site]
                    obj=noun+'s'*pl
                    core=[sub,modal[(i+3*j+k)%4]]+['not']*neg+[v,numbers[(2*i+j+k)%4]if pl else 'the',obj]
                    a=[pre.capitalize(),*loc[1:],',']+core
                    b=core+['who','are' if pl else 'is']+loc
                    group=len(S)//2
                    for m,row in enumerate([a,b]):
                        head=[row.index(sub),row.index(v),row.index(obj)]
                        tail=[row.index(site)-u for u in [2,1,0]]
                        S.append(row+['.'])
                        G.append([dict(group=group,mode=m+1,head=head,tail=tail,neg=neg,plural=pl,family=k,
                                       front=[x.lower()for x in a],relative=[x.lower()for x in b])])
assert len(S)==len({tuple(row)for row in S})==1536
assert not allprior & {tuple(w.lower()for w in row)for row in S}
ids=np.random.default_rng(1296).permutation(len(S))
tick();record('source',[S[i]for i in ids]);record('reference',[G[i]for i in ids])
record('report',dict(events=len(S),pairs=len(S)//2,names=len(people),objects=len(occ),locations=len(places),verbs=len(verbs),prior_panels=len(old)+2))


assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
