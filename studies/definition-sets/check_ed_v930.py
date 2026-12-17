"""V930. Read only the frozen neural packets and train-only role annotations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1550 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import torch
from torch.nn import functional as F
from model_ed_v895 import Event,unit
from bridge_ed_v930 import fit,route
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
bank=fit(read('research/artifacts/ed_v895_data_dec16/guide.json'),[em[i:j]for i,j in zip(o[:1536],o[1:1537])],tokenizer(),dict(np.load('research/artifacts/ed_v929_dec17/graph.npz')),read('research/artifacts/ed_v900_dec17/keys.json')['vocab'])
assert bank['cues'].isfinite().all() and all(v.isfinite().all()for v in bank['affinity'])
with (root/'bridge.pt').open('xb')as f:torch.save(bank,f)
del bank
bank=torch.load(root/'bridge.pt',map_location='cpu',weights_only=True)
b=np.load('runs/ed_v911_dec17/features.npz')
split=len(o)-1-1536
em=np.concatenate([em[o[1536]:],b['emitted']])
o=np.concatenate([o[1536:]-o[1536],o[-1]-o[1536]+b['offsets'][1:]])
startrow=0
h=torch.from_numpy(np.concatenate([a['packet'][-int(o[split]):],b['packet']]))
net=Event(*[torch.from_numpy(a[k])for k in ('anchors','prior')],'early')
net.load_state_dict(torch.load('runs/ed_v895_dec16/early_384.pt',weights_only=True,map_location='cpu')['model'])
net.requires_grad_(False).eval()
raw=torch.load('runs/ed_v784_dec16/full_0392/layer_00.pt',mmap=True,weights_only=True,map_location='cpu')
table=raw['table'][0].float()
def dec(k):return raw['decode.'+k][0].float()
def lin(x,k):return F.linear(x,dec(k+'.weight'),dec(k+'.bias'))
def fixed(x):
    charge()
    return unit(lin(F.gelu(lin(F.layer_norm(x,(384,),dec('0.weight'),dec('0.bias')),'1')),'3'))
store={}
def push(**items):
    for k,v in items.items():store.setdefault(k,[]).append(v.cpu())
def run(rows):
    charge()
    idx=torch.nn.utils.rnn.pad_sequence([torch.arange(o[j],o[j+1])for j in rows],batch_first=True,padding_value=-1)
    mask=idx>=0
    packet=h[idx]*mask[...,None]
    pred=torch.as_tensor(em,dtype=torch.long)[idx].masked_fill(~mask,0)
    code=fixed(packet)*mask[...,None]
    r=net.latent(packet,code,mask)
    r['relative']=net.relative
    def apply(v):
        charge()
        return route(r,code,pred,mask,dict(bank,affinity=v))
    normal,shuffled,direct=[apply(v)for v in bank['affinity']]
    val,s,unique,active,roles,pair,neg,key,query,head=normal
    for u in [shuffled,direct]:
        for j in (0,6,7,8,9):assert torch.equal(normal[j],u[j])
    # No evidence in this branch, equal posterior; ablate only the sense pathway.
    empty=torch.ones_like(s)*.5
    return dict(scramble=shuffled[1],seeds=direct[1],null=empty,old=r['values'],values=val,original=r['sense'],sense=s,neg=r['polarity'],scoped=neg,selected=key,query=query,head=head,roles=roles,active=active,unique=unique,pair=pair,choice=r['choice'])
for i in range(startrow,len(o)-1,16):
    rows=list(range(i,min(i+16,len(o)-1)))
    b=run(rows)
    if i==startrow:assert all(torch.equal(b[k],v)for k,v in run(rows).items())
    push(**b)
store={k:torch.cat(q)for k,q in store.items()}
v,u,s,t,p,e=[store[k]for k in ['values','old','sense','original','neg','scoped']]
# Exact full-vocabulary argmax. A perturbation certificate avoids redoing
# matrix multiplication where no competitor can close the baseline margin.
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
for key,vs,ss,pp in [('base',v,t,e),('both',v,s,e),('invert',v,s.flip(1),e),('reverse',v[:,[0,2,1,3,4]],s,e),('negate',v,s,1-e),('scrambled',v,store['scramble'],e),('direct',v,store['seeds'],e),('empty',v,store['null'],e)]:
    measure(key,vs,ss,pp)
save('output.npz',**{k:q.numpy()for k,q in store.items()})
assert all(sha(k)==v for k,v in plan['files'].items())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
