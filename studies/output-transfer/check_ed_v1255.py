"""V1255. A shared coverage decision at every site. Keep the blank prior distinct and control for the number of switches."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+5*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==6 and plan['solve_cap']==0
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



from edges_ed_v1254 import detect,choose
def run():
    z=load(1100,'dev')
    t=np.r_[np.unpackbits(load(1254,'edges')['bits']).astype(bool),True]
    assert len(t)==523777
    p=z['p'];w=z['pw'];u=detect(p,w,t,guard)
    assert len(u)==153559 and np.array_equal(u[:512],detect(p[:512],w[:512],t,guard))
    pred={k:np.concatenate([load(h,'pred')[k]for h in (1250,1251,1252)])for k in ('novel','document','joint','base')}
    assert all(len(v)==len(u)for v in pred.values())
    # A randomized routing control with the same number of switches within each morphology.
    ix=np.arange(len(u));rng=np.random.default_rng(1255)
    tag=z['mark']
    for k in range(9):
        v=np.flatnonzero((tag==k)&(u>=0))
        ix[v]=rng.permutation(v)
    assert (tag==tag[ix]).all()
    perm=rng.permutation(1024)
    g=perm[p];order=np.argsort(g,axis=1)
    randomized=detect(np.take_along_axis(g,order,axis=1),np.take_along_axis(w,order,axis=1),t,guard)
    d,n=pred['document'],pred['novel']
    selected=choose(u,d,n)
    assert np.array_equal(selected,np.where(u==0,d,n))
    save('pred',coverage=selected,tag_swap=choose(u[ix],d,n),random_edges=choose(randomized,d,n),
        neutral_blank=np.where(u<0,pred['base'],selected),missing=u,swap=u[ix],random_missing=randomized)
    record('routing',dict(covered=int((u==0).sum()),new=int((u>0).sum()),blank=int((u<0).sum()),
        changed=int((selected!=pred['base']).sum()),permuted_covered=int((randomized==0).sum())))
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=6,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
