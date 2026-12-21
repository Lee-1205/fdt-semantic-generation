"""V1541. Matched queries, prior to anchor assignment and across seven projection stages. No adaptation."""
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
    assert free>105*2**30+2*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==7 and plan['solve_cap']==0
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
# External classifications are exclusively post-hoc assessments. Neither identifiers nor labels train D.
q=dict(load(1096,'model'));r=read(1096,'roots')
z=load(900,'split');lex=read(900,'keys');rev={x:i for i,x in enumerate(lex['vocab'])}
ids=np.array([rev.get(w,1)for w in r]);tag=z['ix'][ids,0];parent=z['parent'][tag]
ok=(z['weight'][ids,0]>.999)&(tag>=40)
k=np.flatnonzero(ok)
assert len(k)==1655 and (~q['train'][k]).sum()==328
freq=np.floor(np.log2(q['counts'][k])).astype('i')
pos=np.array([lex['classes'][c][0]for c in parent[k]])
bucket=np.unique(np.column_stack([freq,(pos=='v').astype('i')]),axis=0,return_inverse=True)[1].ravel()
assert set(pos)==set('nv')
fine=tag[k];coarse=parent[k]
rng=np.random.default_rng(1362)
draw=np.stack([np.lexsort((rng.random(len(k)),bucket))[np.argsort(np.argsort(bucket,kind='stable'))]for _ in range(499)])
assert np.all(bucket[draw]==bucket[None,:])
perm=np.vstack([np.arange(len(k)),draw]);validtrain=q['train'][k]

from components_ed_v1096 import unit
def compare():
    # Keep the same set of allowed neighbours and the same 328 held-out roots.
    queries=np.flatnonzero(~validtrain);refs=np.flatnonzero(validtrain)
    def allowed(a,b):
        x,y=r[k[a]],r[k[b]]
        return x[:3]!=y[:3] and x not in y and y not in x
    ok=np.array([[allowed(u,v)for v in refs]for u in queries])
    qlabels=coarse[perm]
    out={};mats={}
    def score(name,x):
        tick()
        sim=unit(x[queries])@unit(x[refs]).T
        sim[~ok]=-3
        rank=refs[np.argsort(-sim,axis=1,kind='stable')[:,:10]]
        v=(qlabels[:,queries,None]==qlabels[:,rank]).mean((1,2))
        mats[name]=(coarse[queries,None]==coarse[rank]).sum(1)
        out[name]=[float(v[0]),float(v[1:].mean())]
    score('root',q['lex'][k])
    score('source',q['vec'][k])
    p=q['soft'][k]
    score('all_positive',p)
    idx=np.argpartition(-p,23,axis=1)[:,:24]
    w=np.zeros_like(p)
    np.put_along_axis(w,idx,np.take_along_axis(p,idx,axis=1),axis=1)
    score('top24',w)
    v=load(1528,'vectors')
    for name in ['prior','residual','lexical']:score(name,v[name][k])
    save('effects',**mats)
    record('geometry',out)
compare()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
