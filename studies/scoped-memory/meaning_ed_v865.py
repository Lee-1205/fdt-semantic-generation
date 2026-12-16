"""V865. Separate word-form recognition, attachment, and sense from predicate history. No strings in prediction."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==16
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from collections import Counter,defaultdict
import itertools
read=lambda f:json.loads(Path(f).read_bytes())
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
D=Path('runs/ed_v852_dec16')
n=81521
base=np.load(D/'base.npy')
assert base.shape==(n,)
t=np.load(D/'usage.npz')
ee={k:np.load(D/(k+'.npz'))['evidence'] for k in ['usage','mixed','inverse']}
assert all(e.shape==(n,20)for e in ee.values())
map0=read(plan['train'])
assert len(map0)==192 and all(z[0]==-1 and z[2] in (0,1)for z in map0)
y=torch.tensor([1. if row[2]==0 else -1. for row in map0],dtype=torch.float64)
F0,F1=[np.load(plan[k]) for k in ('features','extra')]
off=np.concatenate([F0['offsets'][:-1],44302+F1['offsets'][:-1],73121+np.load(a(863)/'pred.npz')['offsets']])
assert len(off)==2835 and off[-1]==n
ii=np.array([off[i]+z[1] for i,z in enumerate(map0)])
assert max(ii)<off[192] and len(set(ii))==192
X=torch.from_numpy(ee['usage'][ii]).double()
# Collapse repeated occurrences of identical usage vectors, equal weight across the 24 nouns.
X0,rev=X.unique(dim=0,return_inverse=True)
assert len(X0)==24 and torch.equal(torch.bincount(rev),torch.full((24,),8))
y0=torch.zeros(len(X0),dtype=torch.float64).index_add_(0,rev,y)/8
assert y0.abs().min()==1 and y0.sum()==0
M=X0.T@X0+torch.eye(20,dtype=torch.float64)
beta=torch.linalg.solve(M,X0.T@y0)
assert (M@beta-X0.T@y0).abs().max()<1e-10
gate=torch.load(a(863)/'eligibility.pt',weights_only=True,map_location='cpu')
assert gate['threshold']==.5
def member(mem):
    x=torch.from_numpy(mem)
    p=torch.cat([F.normalize(x[:,:128],dim=1),F.normalize(x[:,128:],dim=1)],1)
    return (p.double()@gate['coef']).numpy()
v=np.load(a(863)/'pred.npz')
form=np.concatenate([member(F0['packet']),member(F1['packet']),v['score_split']])
# Predicted dependencies only. Keep D and upstream models unchanged across swaps.
e=np.load(a(862)/'edits.npz')
backup=base.copy()
backup[-8400:]=v['split']
link=t['arg'].copy()
link[-8400:]=e['both_link']
pos=np.repeat(off[:-1],np.diff(off))+link
assert (link>=0).all() and (link<np.repeat(np.diff(off),np.diff(off))).all()
previous=t['gate'].ravel().copy()>0
previous[-8400:]=e['both_gate']>0
# The two learned prototype readouts are computed from the frozen language head over the full vocabulary.
load=lambda f:torch.load(f,weights_only=True,map_location='cpu',mmap=True)
T=load(plan['base'])['table'][0]
state=load(D/'usage_288.pt')['model']
from model_ed_v848 import vocabulary
calls=0
def readout():
    global calls
    guard()
    calls+=2
    assert calls<=plan['max_calls']
    code=F.normalize(F.linear(torch.eye(3)[:2],state['language.weight'],state['language.bias']),dim=1)
    return vocabulary(code,T).argmax(-1).numpy()
codes=readout()
assert codes[0]!=codes[1]
for k in ('mixed','inverse'):
    other=load(D/(k+'_288.pt'))['model']
    for name,b in state.items():
        if name.split('.')[0] in ('form','K','mlp','res','q'):
            assert torch.equal(b,other[name])
    assert np.isfinite(ee[k]).all()  # Cross-talk can modify A as well. No refit.
def predict(b,labels):
    result=dict(form=form,offsets=off,previous=previous,link=link,base=backup,prototypes=labels)
    for name,value in ee.items():
        guard()
        margin=(torch.from_numpy(value).double()@b).numpy()
        z=margin[pos]
        candidate=labels[(z<0).astype(int)]
        strong=np.abs(z)>.5
        result[name+'_margin']=margin
        for mode,select in [('old',previous),('evidence',strong),('all',True)]:
            result[name+'_'+mode]=np.where((form>.5)&select,candidate,backup)
    return result
outputs=predict(beta,codes)
with (root/'contrast.pt').open('xb')as f:torch.save(dict(beta=beta,ridge=1.,threshold=.5),f)
check=predict(load(root/'contrast.pt')['beta'],readout())
assert all(np.array_equal(v0,check[k])for k,v0 in outputs.items())
with (root/'pred.npz').open('xb')as f:np.savez(f,**outputs)
assert all(sha(f)==h for f,h in plan['files'].items()) and not torch.cuda.is_initialized()
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,updates=0,solves=1,pred=sha(root/'pred.npz'),model=sha(root/'contrast.pt'))))
print('CPU_PREFLIGHT_PASS')
