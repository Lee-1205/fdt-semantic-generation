"""V1112. All ten arms rescored after prediction with 18 fixed-margin passes. Separate individual top-1 from correct response to both contexts."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==18 and plan['solve_cap']==0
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

sc=dict(load(1104,'score'));at=sc['at']
prior=load(1103,'pred')
q={'base':prior['joint'],**dict(load(1109,'pred')),**dict(load(1111,'pred'))}
m=load(1105,'diagnostic');a=m['a'];b=m['b']
assert len(a)==2800 and np.array_equal(b,prior['swap_index'][a])
ref=np.full(len(q['base']),-1,dtype=int);ref[at]=sc['reference']
z=load(1107,'dev')['X']
assert np.array_equal(z[a,:201],z[b,:201])
w={**dict(load(1108,'weights')),**dict(load(1110,'weights'))}
roots=m['root'];seen=np.isin(roots,load(1100,'fit_audit')['family'][load(1101,'targets')['at']])
doc=sc['doc']
rng=np.random.default_rng(1112);draw=rng.integers(0,66,(3000,66))
scores={};diag={};delta={}
for part in ('all','supported','ambiguous','withheld','withheld_supported','strict_novel_supported','fit_seen','swap_different'):
    mask=sc[part];y=ref[at[mask]];u=at[mask]
    scores[part]=dict(n=int(mask.sum()),hits={key:int((t[u]==y).sum())for key,t in q.items()})
    correct={k:v[u]==y for k,v in q.items()}
    ci={};counts=np.bincount(doc[mask],minlength=66)[draw].sum(1)
    for key,against in [('signed','base'),('balanced','base'),('balanced','both'),('balanced','signed'),('quarter','base'),('signed','signed_flip'),('balanced','balanced_flip')]:
        guard()
        inc=correct[key].astype(int)-correct[against]
        sample=np.bincount(doc[mask],weights=inc,minlength=66)[draw].sum(1)/np.maximum(1,counts)
        ci[key+'_'+against]=dict(gain=int((inc>0).sum()),loss=int((inc<0).sum()),interval=(100*np.quantile(sample,[.025,.975])).tolist())
    delta[part]=ci
for method,t in q.items():
    guard()
    if method=='base':
        F=m['first'];S=m['second']
    else:
        key=method.split('_')[0];W=w[key];bias=w[key+'_b'];h=np.arange(len(a))
        def margin(u):
            x=z[u,:len(W)]
            if method.endswith('_flip'):x[:,393:]*=-1
            R=x@W+bias
            assert np.array_equal(R.argmax(1),t[u])
            return R[h,ref[a]].astype(float)-R[h,ref[b]].astype(float)
        F=margin(a);S=margin(b)
    hit=(t[a]==ref[a])&(t[b]==ref[b])
    first=(t[a]==ref[a]);second=(t[b]==ref[b])
    diag[method]={}
    for group,x in [('all',np.ones(len(a),bool)),('seen',seen),('held',~seen)]:
        change=(F-S)[x]
        _,inv,N=np.unique(roots[x],return_inverse=True,return_counts=True)
        avg=np.bincount(inv,weights=(change>0)+.5*(change==0))/N
        diag[method][group]=dict(n=len(change),direction=float(((change>0)+.5*(change==0)).mean()),macro=float(avg.mean()),
            both=int((x&hit).sum()),either=int((x&(first|second)).sum()),rank_both=int((x&(F>0)&(S<0)).sum()),
            reversed=int((x&(F<0)&(S>0)).sum()),distinct=int(len(np.unique(roots[x&hit]))))
    assert np.isfinite(F).all()and np.isfinite(S).all()
assert diag['base']['all']['both']==11 and diag['base']['held']['both']==2
record('study',dict(scores=scores,diagnostic=diag,paired=delta))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=18,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
