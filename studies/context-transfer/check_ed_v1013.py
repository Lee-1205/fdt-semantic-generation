"""V1013. Frozen readout; first natural continuous posterior evaluation. No scoring labels, no English vocabulary file."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==300 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch
from model_ed_v1010 import Parent
torch.set_num_threads(3);torch.set_num_interop_threads(1)
A=Path('research/artifacts')
models=[]
for arm in ['graph','joint']:
    net=Parent(arm)
    state=torch.load(Path('runs/ed_v1010_dec17')/(arm+'_1728.pt'),weights_only=True,map_location='cpu')
    assert state['step']==1728 and state['arm']==arm
    net.load_state_dict(state['model']);net.eval()
    models.append(net)
    del state
calls=0
@torch.no_grad()
def predict(a):
    global calls
    guard()
    calls+=2;assert calls<=300
    p,q=[m(torch.from_numpy(a))for m in models]
    assert p.isfinite().all() and q.isfinite().all()
    return np.stack([z.argmax(1).numpy()for z in (p,q,p+q)])
base=A/'ed_v1012_dec17'
for name in ['natural','test','fresh','basis']:
    if name=='natural':
        data=np.load(base/'test.npz');a=data['value'];w=data['w']
        assert len(a)==79777
        sample=predict(a[:1024])
    elif name=='basis':
        a=np.load(A/'ed_v1009_dec17/basis.npz')['value']
        w=np.load(base/'gate.npy')
    else:
        a=np.load(A/('ed_v1008_dec17/'+name+'.npz'))['normal']
        w=np.load(base/(name+'_gate.npy'))
    parts=[predict(a[j:j+1024]) for j in range(0,len(a),1024)]
    out=np.concatenate(parts,1)
    if name=='natural':assert np.array_equal(out[:,:1024],sample)
    assert out.shape==(3,len(w))
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,graph=out[0],joint=out[1],average=out[2],gate=np.where(w>=.5,out[1],out[0]))
assert calls==300
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
