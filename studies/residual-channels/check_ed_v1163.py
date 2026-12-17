"""V1163. Learn cross-space realization by two solves including reverse verification. Score pretraining output weights for disjoint roots. Evaluate six projections. No evaluation sentences, synonyms, new classes or transferred IDs."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==6 and plan['solve_cap']==2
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

from collections import Counter
from components_ed_v1096 import unit
labels=read(1096,'roots');ewt=set(read(1114,'vocab'))
q=dict(load(1096,'model'));idx=load(1092,'shared')['word']
V=read(900,'keys')['vocab'];words=[V[j]for j in idx]
with load(997,'bank2489')as f:
    assert np.array_equal(f['word'],idx)
    W=f['decoder'];W=unit(W-W.mean(0))
assert np.array_equal(W,load(1092,'shared')['lex'])
j={w:i for i,w in enumerate(words)}
# Do not train a classifier for the 7k+ known distributional roots unseen in EWT.
# Learn a common linear change of coordinates on the intersection only.
I=np.array([j.get(w,-1)for w in labels])
tr=(I>=0)&q['train']&np.array([w in ewt for w in labels])
unseen=(I>=0)&np.array([w not in ewt for w in labels])
assert tr.sum()==5221 and not (unseen&tr).any()
x=q['soft'];A=q['D']
P=np.zeros((len(x),192),'f')
for i in range(0,len(x),512):
    guard()
    sl=slice(i,i+512);k=np.argpartition(-x[sl],23,axis=1)[:,:24];k.sort(axis=1)
    vals=np.take_along_axis(x[sl],k,axis=1).astype('f2').astype('f')
    P[sl]=unit(np.einsum('ij,ijk->ik',vals,A[k]))
X=P[tr].astype(float);Y=W[I[tr]].astype(float)
def ridge(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1])*.25,x.T@y).astype('f')
R=ridge(X,Y);test=ridge(X[::-1],Y[::-1])
assert np.allclose(R,test,atol=1.e-6)
score={}
for case,B in [('raw',P[:,:96]),('fitted',P@R),('rotate',np.roll(P,1,axis=1)@R)]:
    stat={}
    for name,cond in [('fit',tr),('held',unseen)]:
        sel=np.flatnonzero(cond);out=[]
        for i in range(0,len(sel),256):
            guard();v=sel[i:i+256];s=unit(B[v])@W.T
            g=s[np.arange(len(v)),I[v]];winner=s.argmax(1)
            out.append(np.stack([winner==I[v],(s>g[:,None]).sum(1)<5,s.max(1),g],1))
        z=np.concatenate(out)
        stat[name]=dict(n=len(z),one=int(z[:,0].sum()),five=int(z[:,1].sum()),correct_mean=float(z[:,3].mean()),peak=float(z[:,2].mean()))
    score[case]=stat
save('projection',R=R,W=W,train=tr,word=idx)
record('audit',score)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=6,solves=2,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
