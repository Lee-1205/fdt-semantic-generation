"""V1787. Predeclare unseen contrasts, keep scoring annotations and exclusion set apart"""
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
    assert free>82*2**30+512*2**20+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==10 and plan['solve_cap']==0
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
# Locked before fitting. Each contrast uses two disjoint objects per intended reading.
# The paraphrase lists are narrow scoring criteria. Never pass them to the generator.
import zipfile
cases=[
 ('break broke broken','bone wrist','promise contract',[107543],[2572443,2674312],'fracture','violate breach'),
 ('lift lifted lifted','weight box','ban restriction',[1978076],[801460],'raise elevate','revoke annul repeal rescind overturn remove'),
 ('plant planted planted','seed tree','idea doubt',[1570056],[736813],'sow','implant'),
 ('beat beat beaten','egg cream','opponent champion',[1420833],[1104324],'whisk whip','defeat overcome vanquish'),
 ('sign signed signed','actor singer','document form',[2415071],[998530],'contract recruit hire','autograph endorse'),
 ('cut cut cut','class lecture','budget salary',[2619895],[430013,244786],'skip','reduce trim lower'),
 ('catch caught caught','conversation whisper','rabbit thief',[2193614,2193844],[1217985,1482779],'overhear hear','capture seize'),
 ('hold held held','meeting concert','cup basket',[1737358],[1604155,1219607],'organize host stage','carry grip grasp'),
 ('ring rang rung','manager sister','bird pigeon',[791110],[1299987],'call telephone phone','band'),
 ('issue issued issued','newspaper magazine','uniform equipment',[969657],[2484912],'publish release','supply distribute'),
 ('cast cast cast','spear net','statue figure',[1509775],[1666666],'throw hurl','mold mould'),
 ('strike struck struck','coin medal','nail drum',[1642647],[1238728,2108439],'mint stamp','hit')]
lex=read(1096,'roots');idx={u:i for i,u in enumerate(lex)}
trans=read(942,'translation')
old=set(load(1770,'links')['obj'].tolist())
d={}
with zipfile.ZipFile(loc(898,'wordnet31.zip'))as z:
    for line in z.read('wordnet31/data.verb').decode().splitlines():
        if not line[:8].isdigit():continue
        p=line.split('|')[0].split()
        for i in range(4,4+2*int(p[3],16),2):
            k=p[i]+'%2:'+p[1]+':%02d::'%int(p[i+1],16)
            if k in trans and len(trans[k])==1:d[int(p[0]),p[i]]=trans[k][0]
tick()
names='helen peter sarah julia eva eric brian george laura edward rachel jane'.split()
panel=[];answers=[];blocked=set()
for j,(forms,a,b,m,n,x,y)in enumerate(cases):
    base,past,part=forms.split()
    for i,(u,v) in enumerate(zip(a.split(),b.split())):
        actor=names[(j+i*5)%len(names)];day=['today','yesterday'][i]
        for neg in (0,1):
            for passive in (0,1):
                for h,obj in enumerate((u,v)):
                    verb=('was '+('not ' if neg else '')+part) if passive else ('did not '+base if neg else past)
                    line=('the '+obj+' '+verb+' by '+actor if passive else actor+' '+verb+' the '+obj)+' '+day
                    panel.append(line.split());blocked.add(idx[obj])
                    offsets=(m,n)[h]
                    answers.append(dict(actor=actor,base=base,object=obj,day=day,original=line,verb=verb,negative=neg,
                        voice=passive,group=j,pair=(len(panel)-1)//2,reading=h,offsets=offsets,
                        meanings=[d[o,base]for o in offsets],accept=(x,y)[h].split()))
assert len(blocked)==48 and not blocked&old and len(answers)==len(set(tuple(row) for row in panel))==192
assert all(w in idx for w in names)
record('source',dict(sentences=panel,docs=[list(range(len(panel)))],queries=[]))
record('labels',answers)
record('exclude',sorted(old|blocked))
record('spec',dict(verbs=12,objects=48,variations=4,old=len(old),excluded=len(blocked|old)))
tick()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
