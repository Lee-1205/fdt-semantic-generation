"""V1411. Register a held scope challenge after locking V1408-1410. Keep inputs and evaluation keys in separate files."""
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
    assert free>105*2**30+2*2**20,('disk',free)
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
pools=[read(1093,'train_words'),read(1199,'fit_source'),read(1093,'dev_words'),read(1121,'words')]+[read(i,'source')for i in [1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279,1286,1291,1296,1300,1303,1308,1311,1322,1330,1333,1338,1365,1381,1389]]
seen={v.lower()for p in pools for s in p for v in s};roots=set(read(1096,'roots'))
names=['Tolkien','Schubert','Goethe','Greene']
objects=['projector','printer','scanner','scooter']
assert all(x.lower()in roots-seen for x in names+objects)
src=[];ref=[]
for i,x in enumerate(names):
    y=names[(i+1)%len(names)]
    for noun in objects:
        for rev in range(2):
            a,b=(x,y)if not rev else(y,x)
            def add(label,words,actor,verb,obj,scope):
                assert words[actor] in (a,b,'I') and words[obj]in (noun,'idea')
                src.append(words+['.'])
                ref.append(dict(cell=[i,noun,rev,label],head=[actor,verb,obj],expected=scope.lower()))
            add('front_particle',[a,'will','set','up','the',noun,'for',b],0,2,5,f'{a} will set up the {noun}')
            add('back_particle',[a,'will','set','the',noun,'up','for',b],0,2,4,f'{a} will set the {noun} up')
            add('negative',[a,'will','not','set','up','the',noun,'for',b],0,3,6,f'{a} will not set up the {noun}')
            add('optional',[b,'asks','whether','or','not',a,'needs','the',noun],5,6,8,f'whether or not {a} needs the {noun}')
            add('optional_short',[b,'asks','whether',a,'needs','the',noun],3,4,6,f'whether {a} needs the {noun}')
            add('embedded',[b,'left','(','not','that',a,'needs','the',noun,')'],5,6,8,f'not that {a} needs the {noun}')
            add('contrast',[a,'will','set','up','the',noun,'for',b,',','not','a','toy'],0,2,5,f'{a} will set up the {noun} , not a toy')
            add('post_verb',['I','have',"n't",'the','slightest','idea','why',a,'lent',b,'the',noun],0,1,5,'i have not the slightest idea')
# Repeated main clauses with different bystanders are intentional.
assert len(set(map(tuple,src)))==len(src)==256
tick(2);record('source',src);record('reference',ref)
record('design',dict(rows=len(src),pools=len(pools),groups=8,people=4,objects=4,
   criterion='one exact lowercased target fragment at its predicted event heads, count missing and spurious separately',
   limits='new root combinations within existing fuzzy vocabulary, correlated reversals, other clauses not scored'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')