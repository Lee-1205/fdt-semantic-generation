"""V1853. Panel size derived from fixed factors, same words and shuffle as stopped V1849"""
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
groups=[('sedrin','sedran'),('karvela','karvena'),('laveth','lavith'),('marelin','marenin'),
        ('jovell','jovelk'),('brello','brella'),('denaly','denary'),('sipreya','sipreyo')]
bad=['rapidly','briskly','eagerly','sternly','angrily','directly','reluctantly','gradually']
names=[w for p in groups for w in p]
assert len(set(names))==16 and all(sum(x!=y for x,y in zip(a,b))==1 for a,b in groups)
old=set(read(1096,'roots')) | {w.lower()for s in read(1093,'train_words')for w in s}
assert not old.intersection(names),old.intersection(names)
forms=[('open','opened','opened','gate','gates'),('carry','carried','carried','basket','baskets'),
       ('send','sent','sent','envelope','envelopes')]
pair=[('visit','visited','visited'),('warn','warned','warned'),('join','joined','joined')]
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
    push(x+' carried the basket today','unsupported')
assert len(lines)==len(set(map(tuple,lines)))==16*3*16+16*3*4+8*2*3*8+8*3*3+6
tick()
perm=np.random.default_rng(1849).permutation(len(lines))
record('source',dict(sentences=[lines[j]for j in perm],docs=[[j] for j in range(len(lines))],queries=[]))
record('labels',[labels[j]for j in perm])
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
