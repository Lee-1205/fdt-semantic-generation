"""V853. Local, post hoc interventions in saved V852 states. No updates or source encoding."""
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
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==8
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
D=Path('runs/ed_v852_dec16')
A=Path('research/artifacts/ed_v850_dec16')
from model_ed_v852 import Binder,vocabulary
def load(f):return torch.load(f,weights_only=True,map_location='cpu')
def read(f):return json.loads(f.read_bytes())
guard()
table=torch.load(plan['base'],weights_only=True,map_location='cpu',mmap=True)['table'][0]
net=Binder(load(plan['parent'])['model'],'usage').eval()
net.load_state_dict(load(D/'usage_288.pt')['model'])
before={k:t.clone()for k,t in net.state_dict().items()}
rows=read(A/'inputs.json')[512:]
Y=np.load('runs/ed_v851_dec16/features.npz')
off=Y['offsets'][512:]
h=torch.from_numpy(Y['h'][off[0]:])
ids=torch.tensor(sum(rows,[]),dtype=torch.long)
assert len(ids)==8400
xx=torch.cat((h,table[ids].half()),-1)
# Use all appearances of the source word, independent of score file. Recompute gate and underlying candidate.
choose=[i for i,row in enumerate(rows) if 5060 in row and len(row)<=32]
assert len(choose)==144
n=max(len(rows[i])for i in choose)
x=torch.zeros(len(choose),n,1664,dtype=xx.dtype)
mask=torch.zeros(len(choose),n,dtype=torch.bool)
loc=[];ix=[]
for b,i in enumerate(choose):
    l=off[i]-3840
    x[b,:len(rows[i])]=xx[l:l+len(rows[i])]
    mask[b,:len(rows[i])]=True
    for j,v in enumerate(rows[i]):
        if v==5060:
            loc.append((b,j))
            ix.append(73121+l+j)
assert len(ix)==176
orig=np.load(D/'usage.npz')
base=np.load(D/'base.npy')[ix]
r,j=torch.tensor(loc).T
calls=0
result={}
for mode in ['replay','null','mixed','inverse']:
    guard();assert calls+2<=8
    if mode=='null':net.context_values.zero_()
    if mode in ['mixed','inverse']:net.context_values.copy_(load(D/(mode+'_288.pt'))['model']['context_values'])
    calls+=1
    noun,edge,gate,code,ch,*rest=net(x,mask)
    calls+=1
    pred=vocabulary(code[r,j],table).argmax(-1).numpy()
    active=gate[r,j].numpy()>0
    output=np.where(active,pred,base)
    if mode=='replay':
        reference=orig['pred'][ix]
        close=float(np.max(np.abs(orig['channel'][ix]-ch[r,j].numpy())))
        assert np.array_equal(reference,output)and close<.001,(close,int((reference!=output).sum()))
    result[mode]=[output.tolist(),pred.tolist(),active.tolist()]
    assert all(torch.equal(t,before[k])for k,t in net.state_dict().items()if k!='context_values')
assert not torch.cuda.is_initialized()and calls==8
guard()
with (root/'rows.json').open('x')as f:json.dump(dict(ix=list(map(int,ix)),results=result),f)
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,updates=0,max_error=close,n=len(ix))))
print('CPU_PREFLIGHT_PASS')
