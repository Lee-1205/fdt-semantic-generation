"""V914. No fine meanings, no document evaluation labels, no target leaf count."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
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
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

from growth_ed_v914 import space,induce,read
N=Path('research/artifacts/ed_v900_dec17')
q=np.load(N/'split.npz')
f=Path('research/artifacts/ed_v913_dec17')
u=np.load(f/'fit.npz')
ix=u['positions'];o=q['offsets'][:30895];words=q['ids'][ix]
row=np.searchsorted(o[1:],ix,side='right')
fold=np.random.default_rng(914).random(30894)<.75
assert len(words)==138019 and row.max()<30894
x,avg=space(u['features'])
tree,stop=induce(x,words,fold[row],guard)
cc=tree['child'];leaves=cc[:,0]<0
assert len(cc)==2*leaves.sum()-1 and tree['count'][leaves].sum()==len(x)
assert np.all(tree['count'][cc[~leaves]].sum(1)==tree['count'][~leaves])
with (root/'tree.npz').open('xb')as f0:np.savez(f0,**tree,avg=avg)
def evaluate(x,k):
    guard()
    ix=read(x,tree,guard)
    assert np.allclose(np.add.reduceat(ix['wt'],ix['offset'][:-1]),1.,atol=1.e-5)
    with (root/(k+'.npz')).open('xb')as fp:np.savez(fp,**ix)
    return [int(len(x)),float(ix['retained'].mean()),float(len(ix['wt'])/len(x)),int(np.diff(ix['offset']).max()),int(len(np.unique(ix['leaf'])))]
stats=dict(leaves=int(leaves.sum()),stop=stop,train=evaluate(x,'train'))
del x
test=np.load(f/'unlabeled.npz')
x,_=space(test['features'],avg)
stats['unlabeled']=evaluate(x,'held')
t=dict(np.load(root/'tree.npz'))
assert all(np.array_equal(t[k],v)for k,v in tree.items())
for n in ['held']:
    b=dict(np.load(root/(n+'.npz')))
    a=read(x[:512],t,guard)
    assert np.array_equal(a['leaf'],b['leaf'][:len(a['leaf'])]) and np.allclose(a['wt'],b['wt'][:len(a['wt'])],atol=1.e-5)
with (root/'stats.json').open('x')as fp:json.dump(stats,fp)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,stats=stats)))
print('CPU_PREFLIGHT_PASS')
