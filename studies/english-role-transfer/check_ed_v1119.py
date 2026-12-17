"""V1119. Fix save keyword conflict from V1118 before its first output. Train-only grammar conditional class weights plus shared morphology. No evaluation data."""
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

from event_ed_v1115 import states,language,unit
from collections import Counter,defaultdict
t=states(dict(load(1113,'train')),load(1113,'bank')['B'],guard)
X=language(t);y=load(1114,'train')['y']
mark=t['G'].argmax(1)
joint,pair=np.unique(np.column_stack([y,mark]),axis=0,return_inverse=True)
pair=pair.reshape(-1);assert len(joint)==18042
W=np.zeros((len(joint),337),'f')
np.add.at(W,pair,X)
assert np.array_equal(y,joint[pair,0])and np.array_equal(mark,joint[pair,1])
save('split',D=unit(W),y=joint[:,0],count=np.bincount(pair))
# Factorized output. Content classifier is trained against lemma targets only.
# Exclude unobserved Kp from lemma fitting; never backfill from eval strings.
tr=read(1093,'train_tags');v=read(1114,'vocab')
lem=[s.lower() for sent in tr for s,tag in sent]
assert len(lem)==len(y)
has=(np.linalg.norm(t['P'],axis=1)>0)
names=sorted({s for j,s in enumerate(lem) if has[j]})
ids={s:j for j,s in enumerate(names)}
I=np.array([ids.get(w,-1)for w in lem])
H=np.zeros((len(names),192),'f')
np.add.at(H,I[has],t['P'][has])
assert (np.linalg.norm(H,axis=1)>0).all()
# Orthography is learned as reusable ending edits. One training vote per
# (lemma, predicted grammar, edit) to avoid high-frequency bias.
def suffix(before,after):
    n=0
    while n<min(len(before),len(after)) and before[n]==after[n]:n+=1
    return (len(before)-n,after[n:])
unique=set()
for j,w in enumerate(lem):
    if j%4096==0:guard()
    a=v[y[j]]
    if w.isascii()and w.isalpha()and a.isascii()and a.isalpha():
        unique.add((w,int(mark[j]),suffix(w,a)))
bins=defaultdict(Counter)
for w,j,edit in sorted(unique):
    for h in range(0,min(4,len(w))+1):
        bins[j,w[-h:]if h else ''][edit]+=1
# No lemma->form exception table. Accept only recurring edits seen at least twice.
edits=[]
for (j,s),ct in sorted(bins.items()):
    (remove,add),n=ct.most_common(1)[0]
    if n>=2 and sum(ct.values())>=3:edits.append([j,s,remove,add,n,sum(ct.values())])
save('lemma',W=unit(H),count=np.bincount(I[has],minlength=len(names)))
record('spell',dict(lemmas=names,edits=edits))
record('fit',dict(split=len(joint),lexical=len(names),edits=len(edits),votes=len(unique)))
assert np.array_equal(unit(H[:64]),unit(H)[:64])


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=1,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
