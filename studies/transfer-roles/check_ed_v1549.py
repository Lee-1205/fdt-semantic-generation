"""V1549. Freeze direction, voice, transfer type and missing-participant contrasts before computing evidence."""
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
from itertools import product
def build():
    # Evaluation-only labels. Every perspective is represented in both voices.
    panel=[('Emma','David','Amy','books'),('Lucy','Daniel','Mike','bikes'),
           ('Susan','Oliver','Paul','chairs'),('Simon','Peter','Kelly','pens'),
           ('George','Alex','Henry','boats'),('Emily','Sarah','Sam','maps')]
    reference=[('buy','bought'),('sell','sold'),('borrow','borrowed'),('lend','lent')]
    rows=[];labels=[]
    for case,(speaker,a,b,noun) in enumerate(panel):
        for v,rev,deny,n,t in product(range(4),*([range(2)]*4)):
            start,end=(b,a) if rev else (a,b)
            act,other,prep=(start,end,'to') if v%2 else (end,start,'from')
            lemma,past=reference[v]
            quant=['two','five'][n]
            date=['today','yesterday'][t]
            item=quant+' '+noun
            finite='did not '+lemma if deny else past
            part='were '+('not ' if deny else '')+past
            styles=dict(ordinary=[act,finite,item,prep,other],passive=[item,part,'by',act,prep,other],
                        passive_last=[item,part,prep,other,'by',act],implicit=[act,finite,item])
            if v%2:styles['double']=[act,finite,other,item]
            for style,phrase in styles.items():
                row=' '.join([speaker,'said that',*phrase,date,'.']).split()
                rows.append(row);labels.append([case,v,rev,deny,n,t,style])
    assert len(set(map(tuple,rows)))==len(rows)==1728
    past=set()
    for i,n in [(1093,'train_words'),(1093,'dev_words'),(1121,'words'),(1458,'source'),(1509,'source'),(1524,'source'),(1534,'source')]:
        past.update(tuple(w.lower()for w in line)for line in read(i,n))
    assert not any(tuple(w.lower()for w in row)in past for row in rows)
    tick()
    order=np.random.default_rng(1549).permutation(len(rows))
    record('source',[rows[i]for i in order]);record('labels',[labels[i]for i in order])
    record('contract',dict(cases=panel,predicates=reference,
      compare='affirmative ordinary and passive: source and destination matched while competing verb has same direction. Independent role reversal. Missing endpoint stays absent.',
      estimate='use historical part under 85. Cooccurring object profiles, mean vectors and raw root baselines. No test labels.',
      split='previously observed 85-94 historical lexical text is excluded from estimation and used for separate descriptive inspection only',
      interventions=['swap','time','quantity','negative','erase_verb','erase_speaker']))
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
