"""V1155. Estimate order by three categorical constructions and learned polarity. One training panel and reversed recount. No change to underlying weights."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==0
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

from order_ed_v1155 import fit,encode_modes,polarity
from packet_ed_v1150 import packets
import re
source=A/'ed_ewt_r217_dec15/en_ewt-ud-train.conllu'
assert sha(source)=='6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c'
w=read(1093,'train_words');d=read(1093,'train_docs')
seq=0;target=[]
for block in source.read_text(encoding='utf8').split('\n\n'):
    if not block.strip()or seq==len(w):continue
    doc=re.search('^# sent_id = (.+)$',block,re.M)[1].rsplit('-',1)[0]
    b=[t.split('\t')for t in block.splitlines()if t.split('\t')[0].isdigit()]
    if doc!=d[seq]or [q[1]for q in b]!=w[seq]:continue
    if seq%128==0:guard()
    target.extend(('Polarity=Neg'in r[5]or 'PronType=Neg'in r[5])and r[7] in ('advmod','det')for r in b)
    seq+=1
assert seq==len(w)==10281 and len(target)==177184
u=dict(load(1145,'fit'));X=u['X'];tags=X[:,192:241].argmax(1)
target=np.array(target,bool);labels=load(1114,'train')['y']
pairs,cnt=np.unique(np.stack([labels[target],tags[target]],1),axis=0,return_counts=True)
axis=[];gram=[]
for (a,b),n in zip(pairs,cnt):
    if n<8:continue
    hits=(labels==a)&(tags==b)
    if n/hits.sum()<.85:continue
    p=X[hits,:192].mean(0)
    if np.linalg.norm(p)<.5:continue
    axis.append(p/np.linalg.norm(p));gram.append(b)
head=dict(axis=np.stack(axis),gram=np.array(gram))
neg=polarity(X,head)
t=load(1144,'train')['target'];h=load(1114,'train')['hits']
rel=read(1144,'classes')['rel'];old=load(1150,'layout')['above']
off,k,site=packets(h,u['o'],t[:,2],t[:,3],rel)
flags=encode_modes(off,k,site,neg[site])
A0=fit(off,k,site,flags,neg[site])
of2,k2,p2=packets(h[::-1],u['o'],t[:,2],t[:,3],rel)
assert np.array_equal(fit(of2,k2,p2,flags[::-1],neg[p2]),A0)
votes=np.bincount(flags@[1,2,4],minlength=8)
assert len(h)==votes.sum()==4676 and np.array_equal(A0[:8].sum(0),A0[8])
save('learned',stats=A0,**head)
record('fit',dict(votes=votes.tolist(),neg_head=len(gram),positives=int(target.sum()),neg_sites=int(neg.sum()),hits=int((neg&target).sum())))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=3,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
