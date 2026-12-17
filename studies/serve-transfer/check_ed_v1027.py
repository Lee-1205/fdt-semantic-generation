"""V1027. Freeze source packets without scoring annotations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==144 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from report_inputs_ed_v1018 import encode
A=Path('research/artifacts')
def read(i,s):return (A/('ed_v%d_dec17'%i)/s)
def load(i,s):return dict(np.load(read(i,s+'.npz')))
lookup={q:i for i,q in enumerate(json.loads(read(900,'keys.json').read_bytes())['vocab'])}
t=load(998,'memory2489');g=load(942,'definition');d=load(1005,'domain');b=load(1008,'basis')

from contrast_ed_v1022 import panels
from model_ed_v1024 import Report
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
T=torch.tensor(np.load(read(1017,'table.npz'))['value'])
net=Report('broad')
state=torch.load('runs/ed_v1024_dec17/broad_768.pt',map_location='cpu',weights_only=True)
assert state['step']==768 and state['arm']=='broad'
net.load_state_dict(state['model']);net.eval()

from local_polarity_ed_v1026 import apply
from contrast_ed_v1022 import mutate
learned=load(1026,'local')
calls=0
@torch.no_grad()
def score(a):
    global calls
    out=[]
    for j in range(0,len(a),256):
        guard();calls+=3;assert calls<=144
        x=torch.tensor(a[j:j+256],dtype=torch.float32)
        (r,h,q),(loc,_,_)=net.encode(x)
        local=apply(x,learned)
        def decode(p):
            y=net.decode((r,h,p))@T.T
            assert y.isfinite().all()
            return y.argmax(2)
        out.append(torch.cat([decode(q),decode(local),loc.argmax(2),h.argmax(1)[:,None],q.argmax(1)[:,None],local.argmax(1)[:,None]],1).numpy())
    return np.concatenate(out)
lines=json.loads(read(1017,'clues_text.json').read_bytes())
sets=panels(lines)
for k in ['did indeed serve','had really served','had never actually served','did not really serve','never actually served','certainly served','had certainly never served','failed to serve','managed to serve','did not fail to serve','did not manage to serve','did not actually serve']:
    sets[k]=[mutate(s,k)for s in lines]
assert len(sets)==24
out={}
for k,rows in sets.items():
    x=encode(rows,lookup,t,g,d,b,guard)
    out[k]=score(x)
    assert out[k].shape==(512,48)
assert calls==144
with (root/'raw.npz').open('xb')as fp:np.savez(fp,**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
