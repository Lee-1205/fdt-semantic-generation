"""V937. Read only the frozen neural packets and train-only role annotations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1350 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import torch
from torch.nn import functional as F
from model_ed_v895 import Event,unit
from packet_ed_v937 import bind,route
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
torch.manual_seed(910)
calls=0
def charge():
    global calls
    guard();calls+=1
    assert calls<=plan['max_calls']
def read(f):return json.loads(Path(f).read_bytes())
def save(f,**s):
    with (root/f).open('xb')as fp:np.savez(fp,**s)

pack=torch.load('research/artifacts/ed_v936_dec17/packets.pt',weights_only=True,map_location='cpu',mmap=True)
assert set(pack)=={'h','code','offset','relative','response'}
o=pack['offset'].tolist()
weights=torch.load('runs/ed_v895_dec16/early_384.pt',weights_only=True,map_location='cpu')['model']
net=Event(weights['K'],weights['V'],'early')
net.load_state_dict(weights);net.requires_grad_(False).eval()
store={}
def run(rows,remove=None):
    idx=torch.nn.utils.rnn.pad_sequence([torch.arange(o[j],o[j+1])for j in rows],batch_first=True,padding_value=-1)
    valid=idx>=0
    h,code,f=[pack[k][idx]*valid[...,None] for k in ('h','code','response')]
    charge();state=net.latent(h,code,valid)
    state['relative']=net.relative
    charge()
    values,head,pol,obj,query,roles=route(state,code,f,valid,pack['relative'])
    res=dict(values=values,head=head,pol=pol,obj=obj,query=query,roles=roles,orig=state['sense'])
    for key,k in [('sense',16),('shuffled',18),('seed',20)]:
        charge()
        y,loc,ok=bind(f,valid,obj,head,state['sense'],k)
        res.update({key:y,key+'_pair':loc,key+'_active':ok})
    return res
for i in range(0,len(o)-1,16):
    rows=list(range(i,min(i+16,len(o)-1)))
    res=run(rows)
    if i==0:assert all(torch.equal(res[k],v)for k,v in run(rows).items())
    for k,v in res.items():store.setdefault(k,[]).append(v)
store={k:torch.cat(q)for k,q in store.items()}
# Detach E side. Serialize the complete state available for the normal D pass.
with (root/'meaning.pt').open('xb')as fp:
    torch.save({k:store[k].contiguous().clone()for k in ['values','sense','pol']},fp)
del pack,weights,res
D=torch.load(root/'meaning.pt',weights_only=True,map_location='cpu')
assert set(D)=={'values','sense','pol'}and all(torch.equal(store[k],v)for k,v in D.items())
v,s,e=[D[k]for k in ('values','sense','pol')]
t=store['orig']
table=torch.load('runs/ed_v784_dec16/full_0392/layer_00.pt',mmap=True,weights_only=True,map_location='cpu')['table'][0].float()
scale=2*table.norm(dim=1).amax()
def measure(key,vs,ss,pp):
    charge()
    z,end=net.decode(vs,ss,pp)
    assert torch.isfinite(z).all()and torch.isfinite(end).all()
    if key=='base':
        best=[];gaps=[]
        for group in z.flatten(0,1).split(256):
            charge()
            vals,ids=(group@table.T).topk(2)
            best.append(ids[:,0]);gaps.append(vals[:,0]-vals[:,1])
        ids=torch.cat(best).view_as(end)
        gap=torch.cat(gaps).view_as(end)
        store['certificate']=gap
        store['base_z']=z
        store['base_ids']=ids
    else:
        ids=store['base_ids'].clone()
        redo=(z-store['base_z']).norm(dim=-1)*scale+.0002>=store['certificate']
        store[key+'_redo']=redo
        if redo.any():
            out=[]
            for group in z[redo].split(256):
                charge()
                out.append((group@table.T).argmax(1))
            ids[redo]=torch.cat(out)
    store[key]=ids.masked_fill(end>0,199998)
for key,vs,ss,pp in [('base',v,t,e),('both',v,s,e),('invert',v,s.flip(1),e),('reverse',v[:,[0,2,1,3,4]],s,e),('negate',v,s,1-e),('scrambled',v,store['shuffled'],e),('direct',v,store['seed'],e),('empty',v,torch.full_like(s,.5),e)]:
    measure(key,vs,ss,pp)
save('output.npz',**{k:q.numpy()for k,q in store.items()})
assert all(sha(k)==v for k,v in plan['files'].items())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
