"""V866. Geometric support diagnostic from the write subspace. No noun table, gold tags or raw position fed to the reader."""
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
from model_ed_v852 import Binder
load=lambda f:torch.load(f,weights_only=True,map_location='cpu',mmap=True)
table=load(plan['base'])['table'][0]
net=Binder(load(plan['parent'])['model'],'usage').eval()
net.load_state_dict(load(D/'usage_288.pt')['model'],strict=True)
net.requires_grad_(False)
events=read(plan['readings'])
pos=read(plan['locs'])
# Use the write corpus only, no word from the held-out questions selected.
assert len(pos)==512
ids=sorted({v[p[1]]for v,p in zip(events[:512],pos)})
assert len(ids)==64
calls=0
def encode(t):
    global calls
    guard()
    calls+=1
    assert calls<=16
    ix,w=net.static(table[t].half())
    return torch.zeros(len(t),1024,dtype=torch.float64).scatter_(1,ix,w.double())
A=encode(torch.tensor(ids))
assert int(torch.linalg.matrix_rank(A))==64
U=torch.linalg.qr(A.T,mode='reduced')[0]
assert (U.T@U-torch.eye(64)).abs().max()<1e-9
assert (A@U@U.T-A).abs().max()<1e-9
# Only the aggregate projection is retained. Test for lexical support separately from meaning.
P=U@U.T
with (root/'projection.pt').open('xb')as f:torch.save({'projection':P,'threshold':.5},f)
del A,U,ids,pos
rows=read(plan['input'])+read(plan['new_input'])+events[512:]
off=np.cumsum([0]+list(map(len,rows)))
t=np.concatenate(rows)
bound=np.unique(np.r_[off,np.flatnonzero(np.isin(t,[13,30,0]))+1])
assert len(t)==81521 and len(off)==2835
unique,rev=np.unique(t,return_inverse=True)
assert len(unique)<4096
R=F.normalize(encode(torch.tensor(unique)),dim=1)
def energy(M):
    return ((R@M)*R).sum(1).numpy()[rev]
support=energy(P)
assert np.isfinite(support).all() and min(support)>-1e-9 and max(support)<1.00000001
assert np.allclose(support,energy(load(root/'projection.pt')['projection']),rtol=0.,atol=1e-12)
perm=torch.randperm(len(P),generator=torch.Generator().manual_seed(866))
sham=energy(P[perm][:,perm])
del R,t,rev,rows,events,unique,perm,P
ref=np.load(a(865)/'pred.npz')
assert np.array_equal(ref['offsets'],off)
edit=ref['form']>.5
links=ref['link']+np.repeat(off[:-1],np.diff(off))
base=ref['base']
labels=ref['prototypes']
assert (len(labels),len(base))==(2,81521)
segments=np.searchsorted(bound,np.arange(len(links)),side='right')-1
def resolve(s,mode):
    # Distance and model-predicted edge only; do not look across input punctuation.
    j=np.full(len(base),-1,dtype=int)
    for i in np.flatnonzero(edit):
        lo,hi=bound[segments[i]:segments[i]+2]
        best=links[i]
        if mode!='nearest' and lo<=best<hi and s[best]>.5:
            j[i]=best
        elif mode!='edge':
            ids=np.flatnonzero(s[lo:hi]>.5)+lo
            ids=ids[ids!=i]
            if len(ids):j[i]=ids[np.argmin(abs(ids-i)+.25*(ids<i))]
    return j
outputs=dict(offsets=off,bounds=bound,support=support,sham=sham)
def score(s,mode):
    j=resolve(s,mode)
    y={}
    for condition in ['usage','mixed','inverse']:
        margin=ref[condition+'_margin'][np.maximum(j,0)]
        y[condition]=np.where(j>=0,labels[(margin<0).astype(int)],base)
    return dict(pos=j,**y)
for key,s,mode in [('edge',support,'edge'),('nearest',support,'nearest'),('backoff',support,'backoff'),('shuffled',sham,'backoff')]:
    z=score(s,mode)
    if key=='backoff':
        ctrl=score(s,mode)
        assert all(np.array_equal(z[k],ctrl[k])for k in z)
    outputs.update({key+'_'+k:y for k,y in z.items()})
guard()
with (root/'pred.npz').open('xb')as f:np.savez(f,**outputs)
assert all(sha(f)==h for f,h in plan['files'].items()) and not torch.cuda.is_initialized()
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,updates=0,rank=64,pred=sha(root/'pred.npz'),model=sha(root/'projection.pt'))))
print('CPU_PREFLIGHT_PASS')
