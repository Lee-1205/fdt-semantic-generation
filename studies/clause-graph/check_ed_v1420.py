"""V1420. Distinct particle modal conditions. Preserve contrastive questions and long rows."""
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
    assert free>105*2**30+3*2**20,('disk',free)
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
pools=[read(1093,'train_words'),read(1199,'fit_source'),read(1093,'dev_words'),read(1121,'words')]+[read(i,'source')for i in [1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279,1286,1291,1296,1300,1303,1308,1311,1322,1330,1333,1338,1365,1381,1389,1411]]
seen={v.lower()for p in pools for s in p for v in s};roots=set(read(1096,'roots'))
names=['Kepler','Verdi','Hannibal','Confucius']
objects=['beacon','baton','briefcase','toaster']
assert all(x.lower() in roots-seen for x in names+objects)
assert all((x+'s') not in seen and (x+'s') not in roots for x in objects)
source=[];ref=[]
def add(group,tokens,events,pair=None):
    assert tokens[-1]!='.'
    for a,b,c in events: assert 0<=a<b<c<len(tokens)
    source.append(tokens+['.'])
    ref.append(dict(group=group,events=events,pair=pair))
# Counterbalance names, relation direction, two alternative operators and lexical material.
chains=[]
for i,name in enumerate(names):
    other=names[(i+1)%4]
    for j,noun in enumerate(objects):
        for rev in range(2):
            a,b=(other,name)if rev else(name,other)
            s=names[(i+2)%4]
            for main,op in [('asked','whether'),('knows','why'),('said','that'),('remembers','how')]:
                for neg in range(2):
                    aux=['will']+(['not']if neg else [])
                    tok=[a,main,op,b]+aux+['move','the',noun]
                    add('complement_'+op,tok,[[3,len(tok)-3,len(tok)-1]],(i,j,rev,main,neg))
            add('alternative',[a,'asked','whether','or','not',b,'needs','the',noun],[[5,6,8]])
            add('boundary',['I','have',"n't",'the','slightest','idea','why',b,'sold' if rev else 'bought','the',noun],[[0,1,5],[7,8,10]])
            for adv in ('up','down'):
                add('particle',[a,('could' if rev else 'should'),'not','pick' if adv=='up' else 'put',adv,'the',noun],[[0,3,6]])
            for neg in range(2):
                for op in ('before','after'):
                    for q in ('two','seven'):
                        t=[a,'could']+(['not']if neg else [])+['invite',b,op,s,'found',q,noun+'s']
                        ev=[[0,2+neg,3+neg],[5+neg,6+neg,8+neg]]
                        add('sequence',t,ev,(i,j,rev,op,neg,q))
                        chains.append((t,ev))
rng=np.random.default_rng(1417)
# Never use these outputs for fitting. Long rows deliberately reuse the short material.
for size in (16,128,256):
    perm=rng.permutation(len(chains))[:size];tokens=[];events=[]
    for j,k in enumerate(perm):
        if tokens:tokens.append(['and','but','or'][j%3])
        seq,ev=chains[k];offset=len(tokens);tokens.extend(seq)
        events.extend([[u+offset for u in h]for h in ev])
    add('long',tokens,events)
assert len(source)==len(set(map(tuple,source)))==643
assert not {tuple(t)for t in source}.intersection(tuple(s) for p in pools for s in p)
tick(2);record('source',source);record('reference',ref)
record('design',dict(rows=len(source),pools=len(pools),names=names,objects=objects,
   tokens=sum(map(len,source)),max_tokens=max(map(len,source)),events=sum(len(r['events']) for r in ref),
   score='All lower-case words except final punctuation. Normalize contracted negation. Include matrix and all operators. Separate head tuples and missing/extra events.',
   limits='Known bank roots, novel relative to listed role and challenge pools. Long rows reuse clauses. No blind claim.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
