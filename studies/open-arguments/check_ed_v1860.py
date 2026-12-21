"""V1860. Third locked name set. Eight matched document triples with 8190 intervening event references"""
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
    assert free>82*2**30+512*2**20+9*2**20,('disk',free)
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
# Cross unfamiliar minimal pairs with familiar English events. No sampling by performance.
groups=[('ramuel','ramuen'),('valsha','valsia'),('kenril','kenrin'),('taviel','tavien'),
        ('veraly','verely'),('hedric','hedrin'),('pimora','pimona'),('danver','danven')]
bad=['smoothly','calmly','curiously','gracefully','loudly','gently','steadily','wearily']
names=[w for p in groups for w in p]
assert len(set(names))==16 and all(sum(x!=y for x,y in zip(a,b))==1 for a,b in groups)
old=set(read(1096,'roots')) | {w.lower()for s in read(1093,'train_words')for w in s}
assert not old.intersection(names),old.intersection(names)
forms=[('close','closed','closed','gate','gates'),('push','pushed','pushed','box','boxes')]
pair=[('call','called','called'),('follow','followed','followed'),('invite','invited','invited')]
lines=[];labels=[]
def push(s,kind,**kw):
    lines.append(s.split())
    labels.append(dict(original=s,kind=kind,**kw))
def events(a,b,v,p,t,day,kind,qty=''):
    for neg in (False,True):
        for ps in (0,1):
            s=(b+(' were' if qty else ' was')+(' not 'if neg else ' ')+t+' by '+a if ps else
               a+' '+('did not '+v if neg else p)+' '+b)
            push(s+' '+day,kind,actor=a,patient=b,day=day,negative=neg,voice=ps,quantity=qty,base=v)
for a in names:
    for v,p,t,n,pl in forms:
        for d in ('today','yesterday'):
            for num in ('','three'):
                events(a,'the '+(num+' '+pl if num else n),v,p,t,d,'event',num)
    for v,p,t in pair:
        push(a+' might '+v+' the child today','modal')
        push('if '+a+' '+p+' the child today we left','conditional')
        push(a+' never '+p+' the child yesterday','never')
        push(a+' '+p+' the child and left yesterday','conjunction')
for a,b in groups:
    for x,y in [(a,b),(b,a)]:
        for v,p,t in pair:
            for d in ('today','yesterday'):events(x,y,v,p,t,d,'relation')
for adv in bad:
    for v,p,t,n,pl in forms:
        push(adv+' '+p+' the '+n+' today','adverb')
        push('the '+n+' was '+t+' by '+adv+' today','invalid')
        push(adv+' '+v+' the '+n+' today','imperative')
for x in ['ab','x','b7x','n47','ma-lu','abcdefghijklmnop']:
    push(x+' pushed the box today','unsupported')
assert len(lines)==len(set(map(tuple,lines)))==16*2*16+16*3*4+8*2*3*8+8*2*3+6
tick()
rng=np.random.default_rng(1860)
perm=rng.permutation(len(lines))
rows=[labels[j]for j in perm]
# Pair of documents: A→B versus B→A at position zero, then common distractors
# and the same final mention. Third document omits both names until that mention.
docs=[]
for a,b in groups:
    def pick(x,y):
        return next(j for j,t in enumerate(rows)if t['kind']=='relation'and t['base']==pair[0][0]
               and not t['negative'] and t['voice']==0 and t['actor']==x and t['patient']==y and t['day']=='yesterday')
    filler=[j for j,t in enumerate(rows)if t['kind']in ('event','relation')and not {a,b}.intersection(t['original'].split())]
    mid=rng.choice(filler,8190,replace=True).tolist()
    end=next(j for j,t in enumerate(rows)if t['kind']=='event'and t['actor']==a and t['voice']==1 and t['negative'] and t['day']=='today')
    for first in [pick(a,b),pick(b,a),filler[0]]:docs.append([first]+mid+[end])
record('source',dict(sentences=[lines[j]for j in perm],docs=docs,queries=[]))
record('labels',rows)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
