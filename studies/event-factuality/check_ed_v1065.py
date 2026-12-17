"""V1065. Variable count predicted segmentation. No output labels, no order access."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==128 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

from scope_inputs_ed_v1034 import encode
A=Path('research/artifacts')
def read(i,s):return (A/('ed_v%d_dec17'%i)/s)
def load(i,s):return dict(np.load(read(i,s+'.npz')))
lookup={q:i for i,q in enumerate(json.loads(read(900,'keys.json').read_bytes())['vocab'])}
t=load(998,'memory2489');g=load(942,'definition');d=load(1005,'domain');b=load(1008,'basis')

from data_ed_v779 import tokenizer
import torch
torch.set_num_threads(2)
codec=tokenizer()

from stream_ed_v1039 import windows,predict,bindall
from model_ed_v1060 import Events
from bind_ed_v1065 import bindtyped,qualify
from collections import Counter
torch.set_grad_enabled(False)
torch.set_num_threads(3)
calls=0
charged=Counter()
def charge(k):
    global calls
    assert calls<plan['max_calls']
    calls+=1;charged[k]+=1
T=np.load(read(1034,'bpe.npy'))
evidence=None
state=torch.load("runs/ed_v1060_dec17/full_768.pt",weights_only=True,map_location='cpu')['model']
net=Events('full',evidence)
net.load_state_dict(state,strict=True)
net.eval()
def features(lines):
    return encode(lines,lookup,t,g,d,b,guard,codec,T)
lines=json.loads(read(1064,'input.json').read_bytes())
assert len(lines)==1050
recs=windows(lines,features,net,charge,guard)
repeat=windows(lines[8:16],features,net,charge,guard)
assert all(torch.allclose(x,y,atol=1.e-4,rtol=1.e-4)for a,c in zip(repeat,recs[8:16])for x,y in zip(a,c))
bank={**load(1043,'centers'),**{'value':load(1033,'sign')['value']}}
bank.update({('limit'if k=='threshold'else k):v for k,v in load(1063,'evidence').items()})
v,m,o,cuts,previous=bindtyped(net,recs,bank,charge,guard)
context=json.loads(read(1064,'context.json').read_bytes())
assert len(context)==137
fx=torch.from_numpy(features(context)).float()
charge('context_net');mask=(fx[:,:,-128:].abs().sum(-1)>0).float()
op_raw,sg_raw=net.status(net.read(fx)[1],mask[:,None,:])
op,sg,_=qualify(fx,{k:torch.from_numpy(x)for k,x in bank.items()})
with (root/'context.npz').open('xb')as f:np.savez(f,predicted=op.numpy(),direct=op_raw[:,0].argmax(1).numpy())
assert all(torch.equal(x,state[k])for k,x in net.state_dict().items())
with (root/'packet.npz').open('xb')as f:np.savez(f,vec=v.numpy(),doc=o)
with (root/'location.npz').open('xb')as f:np.savez(f,cuts=np.concatenate(cuts),positions=m.numpy(),prior=previous.numpy(),tags=torch.cat([r[-1]for r in recs]).numpy(),index=np.cumsum([0]+[len(r[0])for r in recs]))
print('charges',dict(charged),'inferred events',len(v))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
