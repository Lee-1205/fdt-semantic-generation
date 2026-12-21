"""V1408. Estimate typed negation scope and spelling statistics on training documents. No test examples."""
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
    assert free>105*2**30+1*2**20,('disk',free)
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
from collections import Counter
from residual_ed_v1165 import project
g=read(1094,'grammar');roots=read(1096,'roots')
tags=read(1093,'train_tags')
t=load(1144,'train')['target'];U=load(1113,'train')
o=U['o'];off=np.repeat(o[:-1],np.diff(o))
end=np.repeat(o[1:],np.diff(o))
w=np.array([x.lower().replace('\u2019',"'")for row in read(1093,'train_words')for x in row])
pos=np.array(g['tags'])[U['g']]
lemma=np.array([x[0].lower()for row in tags for x in row])
rel=np.array(read(1144,'classes')['rel'])[t[:,3]]
b=off+t[:,2]
tick()
neg=np.flatnonzero(lemma=='not')
# Learn which surface fragments express negation in a verbal context.
forms=Counter(w[j] for j in neg if j>off[j] and pos[j-1].startswith('VB') and rel[j]=='advmod')
small=sorted(str(k)for k,n in forms.items()if n>=10 and k!='not')
fixed=Counter(tuple(w[j-2:j])for j in neg if j>=off[j]+2 and rel[j]=='fixed')
interposed=Counter(w[j+1]for j in neg if j>off[j] and j+1<end[j] and pos[j-1]in ('-LRB-',',') and pos[j+1]=='IN' and rel[j+1]=='mark' and b[j+1]==b[j])
exclusion=[j for j in neg if j>off[j] and j+1<end[j] and pos[j-1]==',' and pos[j+1]=='DT']
nominal=sum(b[j]==b[j+1] and rel[j+1]=='det' for j in exclusion)
gate=bool(nominal>=5 and nominal==len(exclusion))
known=[list(map(str,k))for k,n in fixed.items()if n>=5]
assert known and small and interposed
idx=roots.index('not');code=dict(load(1165,'codes'))
tick()
P=project(code['address'][[idx]],code['mass'][[idx]],load(1113,'bank')['B'],guard)
save('axis',P=P)
record('fit',dict(short=small,fixed=known,marks=list(map(str,sorted(interposed))),block=gate,
counts=dict(morph={str(k):v for k,v in forms.items()},fixed=sum(fixed.values()),nominal=int(nominal),nominal_rows=len(exclusion),subordinate=sum(interposed.values()))))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')