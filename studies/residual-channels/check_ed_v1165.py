"""V1165. Compare redundant top scores, all positive directions, residual 24, rotated control and upper input. Four ridge fits plus reverse validation. No diagnostic words or sentences supplied."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==10 and plan['solve_cap']==8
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
from residual_ed_v1165 import residual,project
dev=(I>=0)&(~q['train'])&np.array([w in ewt for w in labels])
assert dev.sum()==1259
A=q['D'];x=q['soft'];vec=q['vec']
ix,w=residual(vec,A,guard)
assert np.all(np.diff(np.sort(ix,axis=1),axis=1)>0)
save('codes',address=ix,mass=w)
Y=W[I[tr]].astype(float)
def ridge(x,y):return np.linalg.solve(x.T@x+np.eye(x.shape[1])*.25,x.T@y).astype('f')
def score(a,mask):
    rows=np.flatnonzero(mask)
    out=[]
    for i in range(0,len(rows),256):
        guard();v=rows[i:i+256];S=unit(a[v])@W.T
        win=S.argmax(1);m=S.max(1);g=S[np.arange(len(v)),I[v]]
        near=(S>g[:,None]).sum(1)<5
        S[np.arange(len(v)),win]=-1
        out.append(np.stack([win==I[v],near,m-S.max(1)],1))
    return np.concatenate(out)
report={};keep={}
for key in ('top24','all','residual24','rotate','precompression'):
    guard()
    if key=='top24':
        k=np.argpartition(-x,23,axis=1)[:,:24];k.sort(axis=1)
        P=project(k,np.take_along_axis(x,k,axis=1).astype('f2'),A,guard)
    elif key=='all':P=unit(x@A)
    elif key=='precompression':P=vec
    else:P=project(ix,w,A,guard)
    if key!='rotate':
        X=P[tr].astype(float)
        R=ridge(X,Y);test=ridge(X[::-1],Y[::-1]);assert np.allclose(R,test,atol=1.e-6)
        keep[key]=R
    else:
        P=np.roll(P,1,axis=1);R=keep['residual24']
    z=P@R
    calib=score(z,dev)
    cut=1.
    for threshold in np.arange(21)/100:
        ok=calib[:,2]>=threshold
        if ok.sum()>=100 and calib[ok,0].mean()>=.90:cut=float(threshold);break
    meas=score(z,unseen);ok=meas[:,2]>=cut
    report[key]=dict(one=int(meas[:,0].sum()),five=int(meas[:,1].sum()),held=len(meas),calibration=len(calib),cut=cut,offered=int(ok.sum()),accepted_correct=int(meas[ok,0].sum()),mean_cosine=float((P[unseen]*vec[unseen]).sum(1).mean()))
    if key=='top24':assert report[key]['one']==3857
save('maps',**keep)
record('comparison',report)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=10,solves=8,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
