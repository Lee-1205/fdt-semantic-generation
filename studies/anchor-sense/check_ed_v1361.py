"""V1361. Post-hoc English readout with context intervention, pairs and resampling by document. No model calls."""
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
    assert free>105*2**30+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==11 and plan['solve_cap']==0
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
p=dict(load(1359,'pred'));sc=dict(load(1104,'score'));at=sc['at'];ref=sc['reference']
pred={k:p[k]for k in ('near','sentence','doc','sign','switch','no_prev','local_only')}
pred['swap_all']=p['doc'][p['swap']]
pred['prior']=load(1233,'pred')['true']
pred['tree']=np.concatenate([load(i,'pred')['primary']for i in (1263,1264,1265)])
assert all(len(x)==153559 and x.min()>=0 and x.max()<1662 for x in pred.values())
rng=np.random.default_rng(1361);draw=rng.integers(0,66,(4000,66))
def delta(x,y,d):
    u=x.astype(float)-y
    a=np.bincount(d,weights=u,minlength=66);m=np.bincount(d,minlength=66)
    den=m[draw].sum(1);num=a[draw].sum(1)
    return dict(gain=int((u>0).sum()),loss=int((u<0).sum()),wins=int((a>0).sum()),defeats=int((a<0).sum()),
        pp=[float(u.mean()*100)]+(np.quantile(num[den>0]/den[den>0],[.025,.975])*100).tolist())
top={}
for k in ('supported','ambiguous','unseen_supported','withheld_supported','strict_novel_supported','swap_different','all'):
    tick()
    g=sc[k];hits={n:r[at[g]]==ref[g]for n,r in pred.items()}
    top[k]=dict(n=int(g.sum()),hits={n:int(y.sum())for n,y in hits.items()},
        delta={a+'_'+b:delta(hits[a],hits[b],sc['doc'][g])for a,b in [('doc','near'),('doc','sentence'),('sentence','near'),('doc','switch'),('doc','no_prev'),('doc','sign'),('doc','swap_all'),('doc','prior')]})
assert top['supported']['hits']['tree']==5254
group=load(1105,'diagnostic');a,b=group['a'],group['b']
gold=np.full(153559,-1,'i');gold[at]=ref
assert np.array_equal(p['swap'][a],b)and np.all((gold[a]>=0)&(gold[b]>=0)&(gold[a]!=gold[b]))
fit=load(1100,'fit_audit')['family'][load(1101,'targets')['at']]
meta=dict(load(1100,'dev_audit'));f=meta['family'];forms=meta['surface']
seen=np.isin(f[a],fit);pairs={}
for name,mask in [('all',a>=0),('seen',seen),('excluded',~seen),('equal_spelling',forms[a]==forms[b])]:
    tick()
    l=a[mask];r=b[mask];e=np.unique(np.sort(np.column_stack([l,r]),axis=1),axis=0)
    both={k:(q[l]==gold[l])&(q[r]==gold[r])for k,q in pred.items()}
    pairs[name]=dict(n=len(l),unique_pairs=len(e),roots=len(np.unique(f[l])),
        hits={k:int(t.sum())for k,t in both.items()},roots_hit={k:len(np.unique(f[l][t]))for k,t in both.items()},
        change={k:int((q[l]!=q[r]).sum())for k,q in pred.items()})
v=read(1101,'vocab');terms=read(900,'keys')['vocab'];details=[]
for l,r in zip(a,b):
    if any((q[l]==gold[l])and(q[r]==gold[r]) for q in pred.values()):
        details.append(dict(positions=[int(l),int(r)],forms=[terms[i]for i in forms[[l,r]]],
            excluded=bool(f[l]not in fit),correct=[v[gold[l]],v[gold[r]]],
            predictions={k:[v[q[l]],v[q[r]]]for k,q in pred.items()}))
record('out',dict(top=top,pairs=pairs));record('local_examples',details)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
