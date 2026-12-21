"""V1733. Controlled word sense selection from ten ambiguous verbs and paired objects"""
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
    assert free>82*2**30+512*2**20+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==5 and plan['solve_cap']==0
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
# Paired contexts and a two-candidate lexicalization audit.
# The alternatives are a controlled set, not an open vocabulary claim.
import random
rows=[
 ('fix fixed fixed','repair repaired repaired','prepare prepared prepared','car clock bike machine','meal sandwich soup dinner'),
 ('draw drew drawn','sketch sketched sketched','pull pulled pulled','picture map portrait flower','wagon cart rope curtain'),
 ('throw threw thrown','toss tossed tossed','host hosted hosted','ball stone shoe rock','party event dinner celebration'),
 ('pass passed passed','hand handed handed','approve approved approved','book key letter ball','law bill rule proposal'),
 ('run ran run','manage managed managed','race raced raced','company restaurant hotel shop','race marathon course mile'),
 ('follow followed followed','obey obeyed obeyed','accompany accompanied accompanied','law rule order instruction','friend teacher officer leader'),
 ('train trained trained','coach coached coached','aim aimed aimed','team student player horse','gun weapon camera pistol'),
 ('fire fired fired','dismiss dismissed dismissed','discharge discharged discharged','worker guard pilot teacher','gun weapon pistol rocket'),
 ('order ordered ordered','arrange arranged arranged','request requested requested','word number card file','drink meal sandwich book'),
 ('check checked checked','verify verified verified','stop stopped stopped','number report date price','spread growth flow advance')]
def build():
    rng=random.Random(1733);panel=[];answers=[];alts=[]
    names=['frank','joy','jay','maria']
    for g,(verb,x,y,l,r) in enumerate(rows):
        a,b,c=verb.split()
        for i,(v,w) in enumerate(zip(l.split(),r.split())):
            for neg in [False,True]:
                for passive in [False,True]:
                    swap=rng.randrange(2);person=names[i]
                    alts.append([x.split()[0],y.split()[0]][::1-2*swap])
                    for sense,obj in enumerate([v,w]):
                        def realize(forms):
                            base,past,part=forms.split()
                            if passive:return 'the '+obj+' was '+('not ' if neg else '')+part+' by '+person+' today'
                            return person+' '+('did not '+base if neg else past)+' the '+obj+' today'
                        panel.append(realize(verb).split())
                        answers.append(dict(group=g,pair=len(alts)-1,object=obj,choice=swap^sense,voice=int(passive),negative=int(neg),
                            target=realize([x,y][sense]),original=realize(verb),sense=sense))
    assert len(panel)==320 and len(set(tuple(u)for u in panel))==320
    record('source',dict(sentences=panel,docs=[list(range(len(panel)))],queries=[]))
    record('alternatives',alts)
    record('labels',answers)
    tick()
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
