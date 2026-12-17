"""V1185. Training only. Five-way type masking; analytic fit for grammatical unknowns and a held-type validation."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==4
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

from unseen_ed_v1185 import *
g=read(1094,'grammar');w=read(1093,'train_words');labels=read(1093,'train_tags')
index={w:i for i,w in enumerate(read(1096,'roots'))}
q=load(1096,'model');bank=(index,q['D'],q['soft'])
by=Counter(w.lower()for line in w for w in line)
types={k for k,n in by.items()if n<=8 and k.isalpha()}
assert len(types)==11935
X=[];Y=[];guess=[];F=[];title=[]
for i in range(5):
    held={w for w in types if fold(w)==i}
    h=mask(g,held,w,labels,guard)
    e,u,idx,keys=features(h,w,lambda word:word.lower() in held,bank,guard)
    assert set(keys)==held and not set(keys)&set(h['seen'])
    X.append(e);Y.extend(g['tags'].index(labels[s][j][1])for s,j in idx);guess.extend(u)
    F.extend([i]*len(idx));title.extend(w[s][j].istitle()and j>0 for s,j in idx)
    guard()
x=np.concatenate(X);del X
y=np.asarray(Y);guess=np.asarray(guess);F=np.asarray(F);title=np.asarray(title)
assert x.shape==(26252,1297)
report={};tables={}
def counts(ok,m):
    return dict(n=int(m.sum()),hits=int((ok&m).sum()),gain=int((ok&(guess!=y)&m).sum()),loss=int((~ok&(guess==y)&m).sum()))
for k,d in [('shape',913),('fuzzy',1297)]:
    guard()
    Q=F==4
    A=scorefit(x[~Q,:d],y[~Q])
    guard()
    scores=[]
    for margin in [0,.05,.1,.2,.35,.5]:
        z,gap=infer(x[Q,:d],guess[Q],A,margin)
        ok=np.where(Q,False,False);ok[Q]=z==y[Q]
        scores.append(dict(margin=margin,all=counts(ok,Q),name=counts(ok,title&Q)))
    best=max(scores,key=lambda j:(j['all']['hits'],j['margin']))
    report[k]=dict(table=scores,best=best)
    tables[k]=scorefit(x[:,:d],y)
    guard()
record('fit',dict(validation=report,total=len(y),types=len(types),baseline=counts(y==guess,Q),mid_title=counts(y==guess,Q&title)))
save('mapping',**tables)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=12,solves=4,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
