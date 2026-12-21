"""V1827. Cross actors; deduplicate subject-free imperatives before shuffling"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
    assert free>82*2**30+512*2**20+4*2**20,('disk',free)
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
# Two names from the general lexicon and two invented names.
# Across verbs this crosses actors instead of assigning one name per event.
groups=[(name,forms,noun,plural) for name in ('david','anna','velmora','zulvane')
        for forms,noun,plural in [
           ('spread spread spread','sheet','sheets'),
           ('spring sprang sprung','trap','traps'),
           ('burst burst burst','bubble','bubbles'),
           ('sing sang sung','hymn','hymns'),
           ('sink sank sunk','ship','ships'),
           ('drink drank drunk','bottle','bottles')]]
rows=[];labels=[]
def push(line,**metadata):
    rows.append(line.split())
    labels.append(dict(original=line,**metadata))
for i,(actor,forms,noun,plural) in enumerate(groups):
    base,past,part=forms.split()
    for day in ('today','yesterday'):
        for qty in ('','two','three'):
            for neg in (False,True):
                for passive in (False,True):
                    patient='the '+(qty+' '+plural if qty else noun)
                    if passive:pre=patient+(' were ' if qty else ' was ')+('not ' if neg else '')+part+' by '+actor
                    else:pre=actor+' '+('did not '+base if neg else past)+' '+patient
                    push(pre+' '+day,kind='event',group=i,base=base,actor=actor,quantity=qty,
                         negative=neg,voice=int(passive),day=day)
# Invalid, imperative and more complex inputs must not silently become simple facts.
for i,(actor,forms,noun,plural) in enumerate(groups):
    base,past,part=forms.split()
    for kind,line in [
        ('adverb','quickly '+base+' the '+noun),
        ('modal',actor+' might '+base+' the '+noun),
        ('clause',actor+' '+past+' the '+noun+' and left'),
        ('polarity',actor+' never '+past+' the '+noun),
        ('singular','the '+noun+' were not '+part+' by '+actor),
        ('plural','the three '+plural+' was not '+part+' by '+actor),
        ('double',actor+' did not not '+base+' the '+noun),
        ('conditional','if '+actor+' '+past+' the '+noun+' we left')]:
        # An imperative has no actor. Include it exactly once per verb.
        if kind=='adverb' and i>=6:continue
        push(line+' today',kind=kind,group=i)
assert len(rows)==len({tuple(row)for row in rows})==750
assert max(map(len,rows))<=20
# Shuffle: worker receives no condition ordering, labels or expected permutations.
perm=np.random.default_rng(1823).permutation(len(rows))
record('source',dict(sentences=[rows[i]for i in perm],docs=[[i]for i in range(len(rows))],queries=[]))
record('labels',[labels[i]for i in perm])
tick()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
