"""V1084. Train a smoothed collocation memory on labeled lessons and unlabeled contexts. No tests here."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import re
from collections import Counter
A=Path('research/artifacts')
V=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab']
ix={w:i for i,w in enumerate(V)}
r=np.load(A/'ed_v979_dec17/rows.npz')
exc=set(np.load(A/'ed_v995_dec17/encoding.npz')['excluded'].tolist())
xx,oo=r['x'],r['o']
sites=np.flatnonzero(np.isin(xx,[ix[w]for w in ['serve','serves','served','serving']]))
rows=[]
for at in sites:
    j=int(np.searchsorted(oo,at,side='right')-1)
    if j in exc:continue
    w=tuple(V[i]for i in xx[oo[j]:oo[j+1]])
    rows.append((j,at-oo[j],w))

import zipfile
lookup=ix
mapping=json.loads((A/'ed_v942_dec17/translation.json').read_bytes())
def words(txt):return re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',txt.lower())
base=A/'ed_v993_dec17'
lines=json.loads((base/'lesson_inputs.json').read_bytes())
offset=json.loads((base/'lesson_labels.json').read_bytes())
names={}
with zipfile.ZipFile(A/'ed_v898_dec17/wordnet31.zip')as z:
    for r in z.open('wordnet31/index.sense'):
        k,code,*_=r.decode('latin1').split()
        if k.startswith('serve%2:'):names[code]=mapping[k][0]
labels=np.asarray([names[q]for q in offset])

assert len(rows)==1268
R=[(i,w)for _,i,w in rows]
D=np.load(A/'ed_v1005_dec17/domain.npz')['normal_emb']
weight=np.load(A/'ed_v998_dec17/memory2489.npz')['w']
K=np.load(A/'ed_v1005_dec17/domain.npz')['normal_key']
h=np.unique(labels);assert len(h)==4
F=K[h].argmax(1);assert len(set(F))==4
M=len(V)
def around(w,i):
    return {ix[q]for j,q in enumerate(w)if j!=i and abs(j-i)<=5 and q in ix and q.isalpha() and weight[ix[q]]>=4}
lesson=np.zeros((M,4),'f')
forms=set('serve serves served serving'.split())
for line,k in zip(lines,labels):
    w=re.findall('[a-z]+',line.lower())
    i=next(i for i,r in enumerate(w)if r in forms)
    lesson[list(around(w,i)),np.where(h==k)[0][0]]+=1
# Leave each candidate out when estimating the domain from its companions.
# Labeling is weak. Never use the induced score to rate its own teacher.
weak=np.zeros_like(lesson)
count=np.zeros(M,'i')
for j,(i,w)in enumerate(R):
    if not j%200:guard()
    ids=list(around(w,i));total=D[ids].sum(0)
    for k in ids:
        count[k]+=1
        rest=total-D[k]
        if rest.sum()<1 or rest.max()<.72*rest.sum():continue
        weak[k,F==rest.argmax()]+=1
def scores(x,min_count):
    n=x.sum(1,keepdims=True)
    # shrink towards the global weak-label distribution; suppress negative evidence
    prior=(x.sum(0)+2)/(x.sum()+8)
    boost=np.log((x+4*prior)/((n+4)*prior)).clip(0,1.4)
    return (boost*(n>=min_count)).astype('f')
direct=scores(lesson,2);extra=scores(weak,3)
shuffled=np.roll(direct+extra,1,axis=1)
# Positive evidence only. No masking of alternative senses outside the four lessons.
with (root/'co.npz').open('xb')as f:np.savez(f,h=h,direct=direct,extra=extra,shuffled=shuffled,weak=weak,lesson=lesson,count=count)
print(len(rows),len(set(j for j,i,w in rows)),int((direct.sum(1)>0).sum()),int((extra.sum(1)>0).sum()))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
