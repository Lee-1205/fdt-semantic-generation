"""V857. Frozen noun usage. Type-disjoint folds. No neural calls, no checkpoint updates."""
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
a=p.parse_args()
root=Path(a.output)
plan=json.loads(Path(a.plan).read_bytes())
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from collections import Counter
q=Path('research/artifacts/ed_v856_dec16')
s=json.loads((q/'local.json').read_bytes())
c=np.load(q/'frozen.npz',allow_pickle=False)
X=torch.zeros(653,6417,dtype=torch.float64)
X[c['r'],c['c']]=torch.from_numpy(c['v'])
A=torch.from_numpy(c['address'])
assert A.shape==(653,1024) and len(s['words'])==len(set(s['words']))==653
Y=s['y']
fold=[int(hashlib.sha256(('857:'+l).encode()).hexdigest(),16)%5 for l in s['words'][:605]]
tally=Counter()
def unit(x):return F.normalize(x,dim=1)
def count(t):
    tally[t]+=1
    assert tally['probe']<=120 and tally['write']<=60
def classify(x,nt,labels):
    guard();count('probe')
    g=unit(x)
    vocab=sorted(set(labels))
    assert len(labels)==nt
    y=torch.tensor([[float(k==u)for u in vocab] for k in labels],dtype=torch.float64)
    h=g[:nt]
    out=(g[nt:]@h.T)@torch.linalg.solve(h@h.T+torch.eye(nt,dtype=h.dtype),y)
    assert torch.isfinite(out).all()
    # A zero feature has no preference and is sent to TRAIN majority.
    out[out.abs().sum(1)==0]=y.sum(0)
    return [vocab[k] for k in out.argmax(1).tolist()]
def select_features(train):
    df=(train>0).sum(0)
    top=torch.argsort(df,descending=True,stable=True)[:1024]
    assert int(df[top[-1]])>=1
    return top
def membership(x,cols):
    # Positive associations only. Empty observations abstain instead of picking arbitrary keys.
    X=x[:,cols]
    v,i=X.topk(8)
    return torch.zeros_like(X).scatter_(1,i,F.normalize(v,p=1,dim=1))
def learn(x,cols):
    # Learn second-order prototypes solely on the training side. Hold out each noun
    # from its own prototype in the training reads, no train item dictionary at test.
    guard()
    t=unit(x)
    f=unit(t[:,cols].T)
    return f@t, f
def infer(x,cols,protos,f=None):
    t=unit(x)
    z=t@protos.T
    p2=protos.square().sum(1)[None]
    if f is not None:
        h=f.T
        p2=p2-2*h*z+h.square()*t.square().sum(1,keepdim=True)
        z=z-h*t.square().sum(1,keepdim=True)
    z=(z/p2.clamp_min(1e-14).sqrt()).clamp(0,1)
    z=z.masked_fill(z<1e-6,0)
    v,i=z.topk(8)
    return torch.zeros_like(z).scatter_(1,i,F.normalize(v.square(),p=1,dim=1))
def write(x,a):
    guard();count('write')
    g=a@a.T
    h=torch.linalg.solve(g+.04*torch.eye(len(g),dtype=g.dtype),g)
    return h@x
def roll(x,seed,n):
    g=torch.Generator().manual_seed(seed)
    perm=torch.arange(len(x))
    freq=((x>0).sum(1).clamp_min(1).log2().long())
    for u,v in [(0,n),(n,len(x))]:
        for f in sorted(set(freq[u:v].tolist())):
            ix=(freq[u:v]==f).nonzero().flatten()+u
            perm[ix]=ix[torch.randperm(len(ix),generator=g)]
    return perm
def run(a,x,nt,labels,seed):
    guard()
    cols=select_features(x[:nt])
    b=membership(x,cols)
    proto,f=learn(x[:nt],cols)
    d=torch.cat([infer(x[:nt],cols,proto,f),infer(x[nt:],cols,proto)])
    # Match the same frequency-stratified control across alternatives.
    pi=roll(x,seed,nt)
    views={'raw':x}
    stats={}
    for k,r in [('legacy',a),('usage',b),('relation',d)]:
        guard()
        assert r.isfinite().all() and r.min()>=0 and int((r>0).sum(1).max())<=8
        views[k+'_address']=r
        views[k+'_write']=write(x,r)
        views[k+'_shuffle']=write(x,r[pi])
        stats[k]=dict(unrouted=int((r[nt:].sum(1)==0).sum()),used=int((r.sum(0)>0).sum()),density=float((r[nt:]>0).double().sum(1).mean()))
    return {k:classify(t,nt,labels) for k,t in views.items()},stats
results={};totals={}
for j in range(6):
    part='dev' if j==5 else 'fold'+str(j)
    test=list(range(605,653))if j==5 else [i for i,v in enumerate(fold)if v==j]
    tr=[i for i in range(605) if i not in test]
    assert not set(tr)&set(test)
    pr,st=run(A[tr+test],X[tr+test],len(tr),[Y[i]for i in tr],857+j)
    truth=[Y[i] for i in test]
    results[part]=dict(test=test,pred=pr,truth=truth)
    totals[part]=dict(n=len(test),statistics=st,correct={k:sum(i==t for i,t in zip(v,truth)) for k,v in pr.items()})
assert sorted(i for k,v in results.items()if k!='dev' for i in v['test'])==list(range(605))
assert tally==Counter(probe=60,write=36)
guard()
assert all(sha(f)==v for f,v in plan['files'].items())and not torch.cuda.is_initialized()
for fn,o in [('trace',results),('aggregate',totals)]:
    with (root/(fn+'.json')).open('x') as f:json.dump(o,f,indent=1)
# Explicit order and fold-stability check.
assert fold==[int(hashlib.sha256(('857:'+l).encode()).hexdigest(),16)%5 for l in s['words'][:605]]
assert torch.equal(A,torch.from_numpy(c['address']))
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,updates=0,solves=tally,trace=sha(root/'trace.json'),summary=sha(root/'aggregate.json'))))
print('CPU_PREFLIGHT_PASS')
