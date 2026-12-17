"""V1045. Fixed decoder in a separate process. Inputs are packets only."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==96 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch
from model_ed_v1036 import Events,readout
from torch.nn.functional import pad
torch.set_num_threads(5);torch.set_grad_enabled(False)
A=Path("research/artifacts")
T=pad(torch.from_numpy(np.load(A/'ed_v1034_dec17/bpe.npy')),(0,1,0,1));T[-1,-1]=1
state=torch.load("runs/ed_v1036_dec17/cut_768.pt",weights_only=True,map_location='cpu')['model']
net=Events('cut',{k:state[k].numpy()for k in ['value','mid','margin']})
net.load_state_dict(state,strict=True);net.eval()
x=torch.from_numpy(np.load(A/'ed_v1044_dec17/packet.npz')['vec'])
assert x.shape[1]==648 and x.shape[0]<=5500 and x.isfinite().all()
calls=0
def decode(x):
    global calls
    guard();assert calls<plan['max_calls'];calls+=1
    v=net.decode((x[:,:640].reshape(-1,1,5,128),x[:,None,640:646],x[:,None,646:648]))
    return readout(v,T)[:,0]
ys=torch.cat([decode(u)for u in x.split(64)])
assert torch.equal(ys[:8],decode(x[:8].flip(0)).flip(0))
assert all(torch.equal(x,state[k])for k,x in net.state_dict().items())
with (root/'tokens.npy').open('xb')as f:np.save(f,ys.numpy())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
