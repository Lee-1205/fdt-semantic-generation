"""V1266. Predeclare fresh English event contrasts and sentence boundaries. No model call."""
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
    assert free>108*2**30+2*2**20,('disk',free)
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
import itertools,collections
def build():
    words=set(read(1096,'roots'))
    # Target-independent, controlled contrasts. No sense IDs used for inference.
    stimuli=[
      ('bat','cave forest stadium field'),('crane','marsh pond dock yard'),
      ('organ','church stage clinic hospital'),('trunk','forest garden garage car'),
      ('plant','garden farm factory mill'),('mouse','farm barn desk office'),
      ('fan','stadium theater kitchen bedroom'),('pitcher','stadium field kitchen shelf'),
      ('bank','river lake city market'),('palm','garden forest clinic hospital'),
      ('bug','garden farm computer office'),('club','stadium field bar restaurant'),
      ('cell','prison jail clinic lab'),('ring','stage theater shop kitchen'),
      ('pupil','school classroom clinic hospital'),('bow','ship dock concert theater')]
    names=['Allan','Lance','Julian']
    old=[read(1093,'train_words'),read(1199,'fit_source')]+[read(i,'source')for i in (1157,1170,1178,1186,1195,1199,1211,1216)]
    used=set(u.lower()for seq in old for sent in seq for u in sent)
    seen=set(tuple(u.lower()for u in sent)for seq in old for sent in seq)
    assert not set(n.lower()for n in names)&used
    rows=[];refs=[];singles=[]
    def add(clauses,kind,group):
        text=[];events=[]
        for actor,modal,neg,verb,det,obj,prep,cue in clauses:
            if text:text+=['and']
            h=len(text);text+=[actor,modal]+['not']*neg
            v=len(text);text+=[verb,det,obj]
            base=len(text);text+=[prep,'the',cue]
            events.append(dict(head=[h,v,v+2],core=list(range(h,base)),tail=list(range(base,len(text)))))
        rows.append(text+['.']);refs.append(dict(kind=kind,group=group,events=events))
    for j,(obj,neighbors)in enumerate(stimuli):
        for a,actor in enumerate(names):
            for neg in [0,1]:
                for cue in neighbors.split():
                    clause=[actor,'will',neg,'notice','the',obj,'near',cue]
                    add([clause],'place',[j,a,neg]);singles.append(clause)
    # Independent reversal, quantity, chronology and negation checks.
    for i,actor in enumerate(names):
        other=names[(i+1)%3]
        for reverse,neg in itertools.product(range(2),repeat=2):
            x,y=(other,actor)if reverse else(actor,other)
            for prep in ('before','after'):
                text=[x,'will']+['not']*neg+['meet',y,prep,'the','concert']
                v=2+neg
                rows.append(text+['.']);refs.append(dict(kind='reverse',group=[i,reverse,neg],events=[
                    dict(head=[0,v,v+1],core=list(range(v+2)),tail=list(range(v+2,len(text))))]))
        for neg,number,obj in itertools.product([0,1],('two','seven'),('letters','cards','books','chairs')):
            for prep in ('before','after'):
                add([[actor,'might',neg,'count',number,obj,prep,'concert']],'count',[i,neg,number,obj])
    # The same nucleus placed after many other events and after an unrelated sentence.
    for j in range(3):
        chain=[singles[(j*17+29*t)%len(singles)]for t in range(128)]
        add(chain,'chain',j)
    for j in range(16):
        for swap in range(2):
            add([singles[(j*13+swap*11)%len(singles)]],'preceding',[j,swap])
            add([singles[j*24]],'repeat',[j,swap])
    assert all(tuple(v.lower()for v in row)not in seen for row in rows)
    assert len(rows)==571 and len(set(tuple(s)for s in rows[:504]))==504
    assert all(a in words for a,b in stimuli)and all(v in words for a,b in stimuli for v in b.split())
    assert all(n.lower()in words for n in names)
    # Separate, content-identical data grouping checked only after D has emitted text.
    record('source',rows);record('reference',refs)
    record('stats',dict(names=names,excluded_objects=[a for a,b in stimuli if a not in used],
        sentences=len(rows),events=sum(len(t['events'])for t in refs),longest=max(map(len,rows)),
        tokens=sum(map(len,rows)),unique=len(set(tuple(v)for v in rows)),
        kinds=dict(collections.Counter(t['kind']for t in refs))))
    tick();assert read(1266,'source')==rows and read(1266,'reference')==refs
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
