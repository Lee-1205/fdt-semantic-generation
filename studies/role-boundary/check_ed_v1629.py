"""V1629. Bounded dot-product matrix for within-parent transfer. Check against direct scalar reduction."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1605 import Watch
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+14*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==16 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
# External classifications are exclusively post-hoc assessments. Neither identifiers nor labels train D.
with load(1096,'model')as bank:q={k:bank[k]for k in ['vec','soft','counts','train']}
r=read(1096,'roots')
z=load(900,'split');lex=read(900,'keys');rev={x:i for i,x in enumerate(lex['vocab'])}
ids=np.array([rev.get(w,1)for w in r]);tag=z['ix'][ids,0];parent=z['parent'][tag]
ok=(z['weight'][ids,0]>.999)&(tag>=40)
k=np.flatnonzero(ok)
assert len(k)==1655 and (~q['train'][k]).sum()==328
freq=np.floor(np.log2(q['counts'][k])).astype('i')
pos=np.array([lex['classes'][c][0]for c in parent[k]])

from components_ed_v1096 import unit
train=q['train'][k];ref=np.flatnonzero(train);query=np.flatnonzero(~train)
def allowed(a,b):
    x,y=r[k[a]],r[k[b]]
    return x[:3]!=y[:3] and x not in y and y not in x
def build():
    # Fixed comparisons. Only compare the same broad parent, exact log-frequency
    # of both alternatives, one matching fine group vs another fine group.
    trip=[]
    for a in query:
        choices=[int(b) for b in ref if parent[k[b]]==parent[k[a]] and allowed(a,b)]
        for b in choices:
            if tag[k[b]]!=tag[k[a]]:continue
            for c in choices:
                if freq[c]==freq[b] and tag[k[c]]!=tag[k[a]]:
                    trip.append((a,b,c))
    return np.array(trip).T
a,b,c=build()
assert len(a) and np.all(tag[k[a]]==tag[k[b]]) and np.all(tag[k[b]]!=tag[k[c]])
idx,inv,num=np.unique(a,return_inverse=True,return_counts=True)
inv=inv.ravel()
labels=[];margins=[];scores=[]
def score(label,x):
    tick()
    y=unit(x)
    # Index a small score matrix, never expand the 93k triples by vector width.
    # Scores are accumulated in float64. Keep each temporary below 24 MiB.
    guard()
    u=y.astype('d')
    sim=u[query]@u[ref].T
    x=np.searchsorted(query,a)
    zz=sim[x,np.searchsorted(ref,b)]-sim[x,np.searchsorted(ref,c)]
    assert np.allclose(zz[:12],np.sum(u[a[:12]]*(u[b[:12]]-u[c[:12]]),axis=1),atol=1e-10)
    guard()
    assert np.isfinite(zz).all()
    m=np.where(abs(zz)<1e-6,.5,zz>0)
    scores.append(np.bincount(inv,weights=m)/num);labels.append(label);margins.append(zz)
score('before',q['vec'][k])
for j,D in enumerate(load(1539,'replay')['D']):
    f=unit(np.maximum(q['vec'][k]@D.T-.12,0.))
    if j==8:assert np.allclose(f,q['soft'][k],atol=2e-6)
    top=np.argpartition(-f,23,axis=1)[:,:24]
    t=np.zeros_like(f)
    np.put_along_axis(t,top,np.take_along_axis(f,top,1),1)
    score('top24_'+str(j),t)
v=load(1528,'vectors')
for name in ('prior','residual','lexical'):score(name,v[name][k])
save('comparisons',triples=k[np.array([a,b,c])],query=k[idx],parent=parent[k[idx]],fine=tag[k[idx]],
    scores=np.array(scores),margin=np.array(margins))
record('protocol',dict(steps=labels,words=len(idx),parents=len(set(parent[k[idx]])),candidates=len(a),available=len(query),
    rule='Each eligible held-out root equally weighted. Parent matched, same alternative frequency bucket, fine tag differs. Tie within 1e-6 counts as half. All selected before looking at similarities.'))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
