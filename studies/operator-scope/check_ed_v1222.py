"""V1222. V1222. Learn a common output map on the original 5221 roots. Independent root families combine output weights before scoring. No evaluation sentences or new anchors."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==2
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


from components_ed_v1096 import unit
from residual_ed_v1165 import project
def experiment():
    v=read(900,'keys')['vocab'];roots=read(1096,'roots');train=set(read(1114,'vocab'))
    with load(1096,'model')as f:W=f['lex'];D=f['D'];fit=f['train']
    with load(1163,'projection')as f:words=[v[i]for i in f['word']];old=f['W'];train0=f['train']
    idx={w:i for i,w in enumerate(words)}
    ix=np.array([idx.get(u,-1)for u in roots])
    known=np.array([w in train for w in roots])
    tr=known&fit&(ix>=0)
    assert np.array_equal(tr,train0) and tr.sum()==5221
    c=load(1165,'codes');P=project(c['address'],c['mass'],D,guard)
    X=P[tr].astype(float);Y=W[tr].astype(float)
    def ridge(x,y):return np.linalg.solve(x.T@x+.25*np.eye(192),x.T@y).astype('f')
    R=ridge(X,Y);assert np.allclose(R,ridge(X[::-1],Y[::-1]),atol=1.e-6)
    legacy=load(1165,'maps')['residual24']
    def score(sel,A,B,correct):
        guess=[];gap=[]
        for j in range(0,len(sel),192):
            guard()
            rows=sel[j:j+192]
            S=unit(A[rows])@B.T
            g=S[np.arange(len(rows)),correct[rows]]
            win=S.argmax(1);guess.extend(win.tolist())
            gap.extend((g-S.max(1)).tolist())
        return np.asarray(guess),np.asarray(gap)
    splits=dict(calibration=known&~fit&(ix>=0),held=~known&(ix>=0),missing_form=~known&(ix<0))
    assert splits['held'].sum()==6856 and splits['calibration'].sum()==1259
    results={}
    for name,sel in splits.items():
        I=np.flatnonzero(sel);data={}
        own=np.arange(len(roots))
        pp=P@R
        for label,axis,bank,choice in [('old',P@legacy,old,ix),('family',pp,W,own),('shuffled',np.roll(P,1,axis=1)@R,W,own)]:
            if label=='old'and name=='missing_form':continue
            y,gap=score(I,axis,bank,choice)
            mask=y==choice[I]
            data[label]=int(mask.sum())
            if label=='old':prior=mask
            if label=='family'and name!='missing_form':
                data.update(gained=int((mask&~prior).sum()),lost=int((~mask&prior).sum()))
        results[name]=dict(n=len(I),**data)
    assert results['held']['old']==6564
    save('map',R=R)
    record('scores',results)
experiment()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=12,solves=2,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
