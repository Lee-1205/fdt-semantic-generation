"""V1463. Fit separate argument and complement logits on EWT train only. Fixed parser."""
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
    assert free>105*2**30+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==35 and plan['solve_cap']==30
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
tick();b=design(a,P,M)
def label(x,q,tag):
    return (R[x]==tag)&(h[x]==q)
Y=label(b['s'],b['p'][b['u']],'nsubj')
L=label(b['l'],b['v'][b['il']],'nsubj')
O=label(b['r'],b['v'][b['ir']],'obj')
K=b['k'][b['iv']];V=adj[K]&(h[K]==b['v'])
fit=dict(M=M)
stats={}
for key,X,y in [('subject',np.vstack([b['S'],b['L']]),np.r_[Y,L]),('object',b['R'],O),('edge',b['V'],V)]:
    tick(10,10)
    fit[key],trace=logistic(X,y,guard)
    stats[key]=dict(positives=int(y.sum()),shape=X.shape,loss=trace)
tick();out=route(a,b,fit)
rows=out['rows'];score=out['score'];order=np.argsort(-score,kind='stable')
ok=np.array([tuple(row)in links for row in rows])
curve=2*ok[order].cumsum()/(len(links)+np.arange(1,len(rows)+1))
best=curve.argmax();cut=score[order[best]]
use=score>=cut
fit['cut']=np.asarray(cut)
stats.update(train_only=True,all_markers=len(ix),prototypes=len(M),eligible=len(rows),reachable=int(ok.sum()),correct=int(ok[use].sum()),selected=int(use.sum()),threshold=float(cut),full=len(links),f1=2*int(ok[use].sum())/(len(links)+int(use.sum())))
save('fit',**fit);save('trace',**out,correct=ok);record('report',stats)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
