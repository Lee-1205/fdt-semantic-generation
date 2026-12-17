"""V931. Read only the frozen neural packets and train-only role annotations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==360 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import torch
from torch.nn import functional as F
from model_ed_v895 import Event,unit
from agreement_ed_v931 import bind
from data_ed_v779 import tokenizer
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
a=np.load('runs/ed_v894_dec16/features.npz')
o=a['offsets'];em=a['emitted']

guide=read('research/artifacts/ed_v895_data_dec16/guide.json')
bank=torch.load('research/artifacts/ed_v930_dec17/bridge.pt',map_location='cpu',weights_only=True)
gap=bank['gap']
assert gap==2 and len(guide)==1536
link=torch.zeros(199998)
for j,g in enumerate(guide):
    for (where,bit) in zip(g['positions'],g['first']):
        assert bit in (0,1)and where[6]-where[5]==gap
        link[int(em[o[j]+where[5]+1])]+=1.
link=link/link.max()
with (root/'syntax.pt').open('xb')as fp:torch.save(dict(link=link,gap=gap),fp)
b=np.load('runs/ed_v911_dec17/features.npz')
split=len(o)-1-1536
em=np.concatenate([em[o[1536]:],b['emitted']])
o=np.concatenate([o[1536:]-o[1536],o[-1]-o[1536]+b['offsets'][1:]])
startrow=0
net=Event(*[torch.from_numpy(a[k])for k in ('anchors','prior')],'early')
net.load_state_dict(torch.load('runs/ed_v895_dec16/early_384.pt',weights_only=True,map_location='cpu')['model'])
net.requires_grad_(False).eval()
raw=torch.load('runs/ed_v784_dec16/full_0392/layer_00.pt',mmap=True,weights_only=True,map_location='cpu')
table=raw['table'][0].float()

# Read frozen source-derived role and selector tensors only. No answers.
with np.load('research/artifacts/ed_v930_dec17/output.npz')as data:
    store={k:torch.from_numpy(data[k])for k in ['values','head','scoped','original','selected','certificate','base_ids','base_z']}
v=store['values'];e=store['scoped'];t=store['original']
pred=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(em[l:r].astype('int64'))for l,r in zip(o,o[1:])],batch_first=True)
mask=torch.arange(pred.size(1))[None,:]<torch.from_numpy(np.diff(o)).long()[:,None]
for k,h0,mode in [('sense',0,'joint'),('meaning',0,'meaning'),('syntax',0,'syntax'),('perm',1,'joint'),('seeds',2,'joint')]:
    def forward():
        charge()
        return bind(pred,mask,store['selected'],store['head'],bank['affinity'][h0],t,link,gap,mode)
    out=forward()
    if k=='sense':assert all(torch.equal(l,r)for l,r in zip(out,forward()))
    store[k],store[k+'_pair'],store[k+'_active']=out
s=store['sense']
scale=2*table.norm(dim=1).amax()
def measure(key,vs,ss,pp):
    charge()
    z,end=net.decode(vs,ss,pp)
    assert torch.isfinite(z).all()and torch.isfinite(end).all()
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

for key,vs,ss,pp in [('both',v,s,e),('invert',v,s.flip(1),e),('reverse',v[:,[0,2,1,3,4]],s,e),('negate',v,s,1-e),('scrambled',v,store['perm'],e),('direct',v,store['seeds'],e),('semantic',v,store['meaning'],e),('grammar',v,store['syntax'],e)]:
    measure(key,vs,ss,pp)
save('output.npz',**{k:q.numpy()for k,q in store.items()})
assert all(sha(k)==v for k,v in plan['files'].items())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
