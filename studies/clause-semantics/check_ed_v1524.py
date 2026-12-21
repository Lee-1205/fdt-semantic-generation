"""V1524. Commit near-substitute versus semantic competitor trials. Label files never enter E or D."""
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
# Near substitutes in a bounded setting. The third item is a plausible but distinct event.
# All three share the same argument nouns and tense. No meaning labels are passed downstream.
groups=[
('bought purchased sold','ticket'),('purchased bought sold','car'),
('selected chose rejected','candidate'),('chose selected refused','offer'),
('finished completed started','project'),('started began finished','course'),
('refused rejected accepted','offer'),('accepted took refused','job'),
('helped assisted hired','driver'),('caught captured released','suspect'),
('obtained acquired lost','permit'),('got received sent','letter'),
('sent shipped received','package'),('liked enjoyed hated','movie'),
('needed required ordered','medicine'),('told informed asked','manager'),
('noticed observed ignored','change'),('made created lost','file'),
('threw tossed caught','ball'),('ordered requested received','copies'),
('ended stopped started','meeting'),('grabbed took dropped','bag'),
('reached contacted hired','lawyer'),('moved carried dropped','box')]
pairs=[('bicycle bike car','sold'),('automobile car bus','bought'),('sofa couch chair','moved'),
       ('present gift package','opened'),('film movie book','liked'),('child kid parent','helped'),
       ('doctor physician nurse','called'),('lawyer attorney judge','hired'),('cab taxi train','took'),
       ('job position offer','accepted'),('shop store office','visited'),('picture photo letter','sent'),
       ('home house office','sold'),('bag sack box','opened'),('plane aircraft train','missed'),
       ('error mistake problem','noticed'),('idea concept project','rejected'),('street road bridge','crossed'),
       ('meal dinner drink','ordered'),('test exam course','finished'),('business company building','sold'),
       ('trip journey meeting','planned'),('dog puppy cat','saw'),('phone telephone radio','found')]
def make():
    prior={tuple(w.lower() for w in s)for i,n in [(1093,'train_words'),(1093,'dev_words'),(1121,'words'),(1458,'source'),(1509,'source'),(1509,'contrast'),(1516,'source')]for s in read(i,n)}
    lines=[];slots=[];truth=[]
    for t,table in enumerate((groups,pairs)):
        for j,(triple,const) in enumerate(table):
            for frame,(actor,other,outer)in enumerate([('Tom','Sarah','said'),('Emma','James','thought'),('George','Julie','reported')]):
                guide=[]
                for swap,deny in [(0,0),(1,0),(0,1)]:
                    for k,w in enumerate(triple.split()):
                        if (swap or deny)and k>0:continue
                        v,o=(const,w) if t else(w,const)
                        a,b=(other,actor) if swap else(actor,other)
                        sentence=[a,outer,'that',b]
                        # Negate the reporting event, preserving the proposition verbatim.
                        if deny:sentence=[a,'did','not',['say','think','report'][frame],'that',b]
                        row=sentence+[v,'the',o,'.']
                        assert tuple(x.lower()for x in row)not in prior
                        guide.append(len(lines));lines.append(row);slots.append(len(sentence)+2*t)
                truth.append(dict(family=t,item=j,frame=frame,indices=guide))
    assert len(truth)==144 and len(lines)==720
    # Shuffle independent unique sentences to prevent sequence or repeat frequency cues.
    order=sorted(set(map(tuple,lines)),key=lambda row:hashlib.sha256(json.dumps(row).encode()).hexdigest())
    locs={row:i for i,row in enumerate(order)}
    for group in truth:group['indices']=[locs[tuple(lines[i])] for i in group['indices']]
    record('source',order);record('evaluation',truth)
    tick()
make()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
