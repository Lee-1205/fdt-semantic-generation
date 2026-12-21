"""V1365. Predeclare English clause attachments with role reversal, negation, time and quantities. Keep evaluation separate. New to listed web grammar and authored sets, not the lexical bank."""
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
def build():
    names='Douglas Dickens Wagner Sherlock Galileo Tesla Teddy Naomi'.split()
    nouns='otter penguin hedgehog llama koala toad swan sparrow'.split()
    pools=[read(1093,'train_words'),read(1199,'fit_source'),read(1093,'dev_words'),read(1121,'words')]+[read(i,'source')for i in [1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279,1286,1291,1296,1300,1303,1308,1311,1322,1330,1333,1338]]
    vocab=set(read(1096,'roots'))
    seen={w.lower()for rows in pools for row in rows for w in row}
    assert len(set(names+nouns))==16
    assert all(w.lower() in vocab-seen for w in names+nouns)
    assert all(w+'s' not in seen for w in nouns)

    items=[];targets=[]
    def add(cells,key):
        sent=[];ev=[];edges=[]
        for a,m,b in cells:
            if sent:sent.append('and')
            for s in [a,b]:
                if s is b: 
                    edges.append([len(ev)-1,len(ev),len(sent),m]);sent.append(m)
                u=len(sent);sent.extend(s)
                ev.append(dict(core=list(range(u,u+len(s))),head=[u,u+len(s)-1-(2 if s[-2] in ('six','seven') else 1),len(sent)-1]))
        items.append(sent+['.']);targets.append(dict(group=key,events=ev,edges=edges))
    verbs=[('help','helped'),('visit','visited'),('greet','greeted'),('warn','warned')]
    long=[]
    for i,x in enumerate(names):
        y=names[(i+3)%8];b=names[(i+5)%8];c=names[(i+2)%8]
        for j,(root0,past)in enumerate(verbs):
            for rg in (0,1):
                for neg in (0,1):
                    for form in ('before','after','because','while'):
                        for quant in ('six','seven'):
                            h,t=(x,y)if rg==0 else (y,x)
                            a=[h]+(['did','not',root0]if neg else [past])+[t]
                            z=[b,'counted',quant,nouns[i]+'s']
                            add([(a,form,z)],['basic',i,j,rg,neg,form,quant])
                            if form in ('before','after') and quant=='six':long.append((a,form,z))
        # The two identical verbs select objects with unrelated uses.
        # Swap the connected object or only a distractor, holding length fixed.
        for j,(v,lo,hi) in enumerate([('played','tennis','music'),('raised','taxes','funds'),('caught','fish','colds'),('drew','pictures','crowds')]):
            for m in ('before','after'):
                for p in (0,1):
                    for q in (0,1):
                        a=[x,v,'some',[lo,hi][p]];z=[c,v,'some',[lo,hi][q]]
                        add([(a,m,z)],['local',i,j,m,p,q])
    rng=np.random.default_rng(1365)
    for i in range(4):
        take=rng.permutation(len(long))[:64]
        add([long[j]for j in take],['long',i])
        for j,t in enumerate(take):add([long[t]],['alone',i,j])
    assert len(items)==1540 and sum(len(y['edges'])for y in targets)==1792
    assert all(all(e['head'][0]<e['head'][1]<e['head'][2]for e in y['events'])for y in targets)
    assert all(len(k)==len(set(k)) for k in [list(map(tuple,items[:1024])),list(map(tuple,items[1024:1280]))])
    tick();record('source',items);record('reference',targets)
    record('report',dict(rows=len(items),events=3584,links=1792,against=len(pools),max_width=max(map(len,items)),word_count=sum(map(len,items)),names=names,nouns=nouns))
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
