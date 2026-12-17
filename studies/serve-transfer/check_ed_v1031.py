"""V1031. Freeze source packets without scoring annotations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==22 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from report_inputs_ed_v1031 import encode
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

from assertion_ed_v1029 import belief
from contrast_ed_v1022 import mutate
learned=load(1029,'signed')
calls=0
@torch.no_grad()
def score(a):
    global calls
    out=[]
    for j in range(0,len(a),256):
        guard();calls+=2;assert calls<=22
        x=torch.tensor(a[j:j+256],dtype=torch.float32)
        (r,h,q),(loc,_,_)=net.encode(x)
        local=belief(x,learned)
        def decode(p):
            y=net.decode((r,h,p))@T.T
            assert y.isfinite().all()
            return y.argmax(2)
        out.append(torch.cat([decode(local),loc.argmax(2),h.argmax(1)[:,None],q.argmax(1)[:,None],local.argmax(1)[:,None]],1).numpy())
    return np.concatenate(out)
lines=json.loads(read(1017,'clues_text.json').read_bytes())
sets={}
for k in ['failed to serve','did not fail to serve','did fail to serve','had failed to serve','never failed to serve','never managed to serve','did not actually fail to serve','had not failed to serve','was unable to serve','almost served']:
    sets[k]=[mutate(s,k)for s in lines]
assert len(sets)==10
pos0=net.pos.detach().clone()
out={}
for k,rows in sets.items():
    lines1=rows[:256]
    out[k]=np.empty((256,28),dtype=np.int64)
    n=np.array([len(s.split())for s in lines1])
    assert n.max()<=23
    for width,legal in [(22,n<=22),(23,n>22)]:
        if not legal.any():continue
        net.pos=torch.nn.Parameter(pos0 if width==22 else torch.cat([pos0,pos0[:,-1:]],1),requires_grad=False)
        x=encode([lines1[i]for i in np.flatnonzero(legal)],lookup,t,g,d,b,guard,width)
        out[k][legal]=score(x)
    out[k+'_extension']=n>22
assert calls==22
net.pos=torch.nn.Parameter(pos0,requires_grad=False)
assert all(torch.equal(q,state['model'][k])for k,q in net.state_dict().items())
with (root/'raw.npz').open('xb')as fp:np.savez(fp,**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
