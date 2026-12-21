"""V1501. Fit document-fold verifier over fixed training candidates. Threshold-only comparator and 90 percent training recall floor."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==63 and plan['solve_cap']==60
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
from link_ed_v1463 import Evidence,design,route
from event_ed_v1115 import states
from connective_ed_v1369 import logistic
tick()
cls=read(1144,'classes')
z=dict(load(1113,'train'));U=states(z,load(1113,'bank')['B'],guard)
a=Evidence(dict(load(1462,'train')),cls);assert np.array_equal(a.o,z['o'])
T=load(1144,'train')['target'];P=U['P']
h=a.lb+T[:,2];R=np.asarray(cls['rel'])[T[:,3]]
at=np.arange(len(h))
adj=(at>a.lb)&(h>at)&np.isin(R,['mark','advmod'])&(R[h]=='ccomp')&(h[h]==at-1)
ix=np.flatnonzero(adj)
pool,counts=np.unique(P[ix],axis=0,return_counts=True)
pool=pool[counts>=3]
matches=P@pool.T>.999
M=pool[matches[ix].sum(0)>=.02*matches.sum(0)]
links=set()
for k in ix:
    v=h[k]
    if T[v,0]<0:continue
    for s in np.flatnonzero((R[a.lb[k]:a.ub[k]]=='nsubj')&(h[a.lb[k]:a.ub[k]]==k-1))+a.lb[k]:
        links.add((s,k-1,k,T[v,0]+a.lb[k],v,T[v,1]+a.lb[k]))
assert len(ix)==668 and len(links)==153 and len(M)==6

from verifier_ed_v1501 import risk
fit=dict(load(1463,'fit'));tr=dict(load(1463,'trace'))
assert np.array_equal(fit['M'],M)
docs=read(1093,'train_docs');assert len(docs)==len(a.o)-1
groups=np.array([int(hashlib.sha256(d.encode()).hexdigest(),16)%5 for d in docs])
fold=groups[a.s[tr['rows'][:,2]]]
feat=risk(a,tr,P,M)
ok=np.array([tuple(row) in links for row in tr['rows']])
assert np.array_equal(ok,tr['correct'])
# No re-ranking. Calibrate precision only among existing responses.
available=tr['score']>=fit['cut']
assert ok[available].sum()==118 and available.sum()==199
at_risk=tr['score']>=fit['cut']-4.
tick()
logs=[];pred=np.full(len(ok),np.nan)
for f in range(6):
    keep=at_risk&(fold!=f)
    tick(10,10)
    coef,log=logistic(feat[keep],ok[keep],guard)
    if f<5:
        pred[fold==f]=feat[fold==f]@coef
    logs.append(dict(n=int(keep.sum()),positive=int(ok[keep].sum()),loss=log))
assert np.isfinite(pred).all()
def select(score):
    ordered=np.flatnonzero(available)
    ordered=ordered[np.argsort(-score[ordered],kind='stable')]
    tp=ok[ordered].cumsum();n=np.arange(1,len(tp)+1)
    # Choose maximum F1 while retaining at least 90 percent of the previous true positives.
    f1=2*tp/(len(links)+n)
    best=np.argmax(np.where(tp>=.9*ok[available].sum(),f1,-1))
    return score[ordered[best]]
cut=select(pred)
def metrics(scores,cut):
    keep=available&(scores>=cut)
    tp=int(ok[keep].sum())
    return dict(selected=int(keep.sum()),true=tp,f1=2*tp/(len(links)+int(keep.sum())))
# Same documents and same recall guard for a threshold-only control.
simple=select(tr['score'])
save('fit',coef=coef,cut=np.asarray(cut),simple=np.asarray(simple))
save('trace',fold=fold,pred=pred,available=available,ok=ok,groups=groups)
record('report',dict(train_docs=len(set(docs)),shape=feat.shape,history=logs,threshold=float(cut),reference=float(simple),out_of_fold=metrics(pred,cut),simple=metrics(tr['score'],simple),refit=metrics(feat@coef,cut)))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
