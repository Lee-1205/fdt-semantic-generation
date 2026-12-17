"""V915. Post-fit independent scoring, no fitting of vector space, splits or classes."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==460 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch
import torch.nn.functional as F
torch.set_num_threads(3);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
def get(k,fn):
    return torch.load('research/artifacts/ed_v'+str(k)+'_dec17/'+fn+'.pt',map_location='cpu',weights_only=True,mmap=True)
D=get(937,'meaning')
net=get(938,'readout')
assert set(net)=={'tone','mix','stop','emission','table'} and set(D)=={'values','sense','pol'}
V,S,N=[D[k] for k in ('values','sense','pol')]
assert [tuple(x.shape)for x in (V,S,N)]==[(1792,5,128),(1792,2),(1792,)]
assert all(t.isfinite().all()and t.untyped_storage().nbytes()==t.nelement()*t.element_size()for t in D.values())
calls=0
def charge():
    global calls
    guard();calls+=1;assert calls<=plan['max_calls']
def norm(v):return F.normalize(v,dim=-1)
def decode(v,s,n):
    charge()
    probs=torch.stack((1-n,n),1)
    nodes=torch.cat([norm(v),norm(s@norm(net['tone']))[:,None,:]],1)
    default=norm((probs@net['emission'].flatten(1)).view(-1,15,128))
    selector=(6*(probs@net['mix'].flatten(1)).view(-1,15,7)).softmax(-1)
    z=norm(selector[:,:,:6]@nodes+selector[:,:,6:]*default)
    return z,probs@net['stop']*32
def read(z,end):
    ids=[]
    for a in z.flatten(0,1).split(256):
        charge()
        ids.append((a@net['table'].T).argmax(1))
    return torch.cat(ids).view_as(end).masked_fill(end>0,199998)
# Random bijective swaps, chosen without labels. Report counts that actually change.
rg=torch.Generator().manual_seed(939)
data={}
for k,j in [('normal',None),('time',0),('count',3),('object',4)]:
    q=V.clone()
    if j is not None:
        perm=torch.randperm(len(q),generator=rg)
        q[:,j]=V[perm,j]
        data[k+'_from']=perm
    z,end=decode(q,S,N)
    if k=='normal':
        a,b=decode(q,S,N)
        assert torch.equal(a,z)and torch.equal(b,end)
    data[k]=read(z,end)
assert calls==425
with (root/'decoded.npz').open('xb')as f:np.savez(f,**{k:v.numpy()for k,v in data.items()})
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
