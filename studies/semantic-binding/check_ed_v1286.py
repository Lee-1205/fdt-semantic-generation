"""V1286. Independent fronted action versus restrictive person attachment panel. Supervision is score-only."""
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
    assert free>108*2**30+3*2**20,('disk',free)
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
old=[read(1093,'train_words'),read(1199,'fit_source')]+[read(i,'source')for i in (1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279)]
seen={u.lower()for panel in old for row in panel for u in row}
allprior={tuple(x.lower()for x in row)for panel in old for row in panel}
roots=set(read(1096,'roots'))
people='Evans Chen Newton Luther Basil Watson Drake Adams'.split()
occupations='beekeeper banker sailor dancer cyclist curator librarian gardener'.split()
places='casino courtyard courthouse planetarium'.split()
assert {x.lower()for x in people+occupations+places}<=roots-seen
S=[];G=[]
def make(j,m,pair,words):
    sub,aux,neg,act,obj,prep,place=words
    pp=[prep,'the',place]
    core=[sub,aux]+['not']*neg+[act,'the',obj]
    front=[prep.capitalize(),'the',place,',']+core
    rel=core+['who','is']+pp
    sentence=[front,rel][m]
    dst=([x.lower()for x in front],[x.lower()for x in rel])
    for tok in sentence:assert tok.lower()in roots or tok in (',','is') and 'be'in roots
    k=sentence.index(act)
    ref=dict(group=pair,mode=m+1,head=[sentence.index(sub),k,k+2],
             tail=[sentence.index(place)-2,sentence.index(place)-1,sentence.index(place)],
             neg=neg,front=dst[0],relative=dst[1],family=j)
    return sentence,ref
def panel():
    for i,s in enumerate(people):
        for j,obj in enumerate(occupations):
            for step in range(3):
                for neg in range(2):
                    verb=('interview','greet','question')[(step+i+j)%3]
                    prep=('in','at','outside','near')[(step+2*i+j)%4]
                    place=places[(step+j+3*i)%4]
                    # Same proposition components in both items. Never encode group IDs or targets.
                    args=[s,('will','might','could')[(step+j)%3],neg,verb,obj,prep,place]
                    pair=len(S)//2
                    for m in range(2):
                        w,r=make(step,m,pair,args)
                        S.append(w+['.']);G.append([r])
    assert len(S)==len({tuple(x)for x in S})==768
    assert not allprior & {tuple(w.lower()for w in row)for row in S}
    # Derange pairs and vary cue ordering so no neighboring input can reveal the answer.
    ids=np.random.default_rng(1286).permutation(len(S))
    lines=[S[i]for i in ids];refs=[G[i]for i in ids]
    tick();record('source',lines);record('reference',refs)
    record('report',dict(pairs=384,events=768,unique_names=len(people),unique_objects=len(occupations),unique_places=len(places)))
panel()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
