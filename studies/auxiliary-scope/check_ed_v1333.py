"""V1333. Distinct unseen combinations and plural controls. New role and quantifier inventory, same short and long procedure."""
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
    assert free>108*2**30+5*2**20,('disk',free)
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
    names='Aeneas Socrates Caesar Napoleon Jove Augustus Jules Solomon'.split()
    nouns='whale raisin stroller acorn alpaca alligator almond arrow'.split()
    pools=[read(1093,'train_words'),read(1199,'fit_source'),read(1093,'dev_words'),read(1121,'words')]+[read(i,'source')for i in [1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279,1286,1291,1296,1300,1303,1308,1311,1322,1330]]
    vocab=set(read(1096,'roots'))
    seen={w.lower()for rows in pools for row in rows for w in row}
    assert len(set(names+nouns))==16
    assert all(w.lower() in vocab-seen for w in names+nouns)
    assert all(w+'s' not in seen for w in nouns)
    items=[];targets=[]
    def add(group,parts):
        words=[];events=[]
        for clause,sub,v,obj in parts:
            if words:words.append('and')
            j=len(words);words+=clause
            events.append(dict(core=list(range(j,len(words))),head=[j+sub,j+v,j+obj]))
        items.append(words+['.']);targets.append(dict(group=group,events=events))
    long=[]
    for i,x in enumerate(names):
        y=names[(i+3)%8];n=nouns[i]+'s'
        for v in ('support','visit','watch','help'):
            for j,(s,o) in enumerate([(x,y),(y,x)]):
                for neg in (0,1):
                    for tense in ['will','would']:
                        clause=[s,tense]+['not']*neg+[v,o]
                        a=(clause,0,len(clause)-2,len(clause)-1)
                        add(['role',i,v,j,neg,tense],[a])
                        if tense=='will':long.append(a)
        for v in ('counting','watching'):
            for q in ('three','four'):
                for k,op in enumerate([['will','be'],['will','not','be'],['will','be','not'],['would','not','be']]):
                    line=[x]+op+[v,q,n]
                    a=(line,0,len(line)-3,len(line)-1)
                    add(['operator',i,v,q,k],[a])
                    if k==1:long.append(a)
    rng=np.random.default_rng(1333)
    for i in range(4):
        clauses=[long[j]for j in rng.permutation(len(long))[:128]]
        add(['long',i],clauses)
        for j,a in enumerate(clauses):add(['alone',i,j],[a])
    assert len(items)==900 and sum(len(t['events'])for t in targets)==1408
    subjects='businessmen freshmen firemen workmen madmen craftsmen fishermen salesmen'.split()
    for i,x in enumerate(subjects):
        assert x in vocab-seen and x[:-3]+'man' in vocab
        for v in ('help','visit'):
            for neg in (0,1):
                q=[x.title(),'will']+['not']*neg+[v,names[i]]
                add(['plural',i,v,neg],[(q,0,len(q)-2,len(q)-1)])
    tick();record('source',items);record('reference',targets)
    record('report',dict(rows=len(items),events=1440,against=len(pools),max_width=max(map(len,items)),word_count=sum(map(len,items))))
build()

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
