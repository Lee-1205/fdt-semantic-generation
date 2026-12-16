"""V868. In-support binding. Isolate the learned pair interaction, positional term, and access to context."""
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
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==128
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
def read(f):return json.loads(Path(f).read_bytes())
guard()
table=torch.load(plan['base'],weights_only=True,map_location='cpu',mmap=True)['table'][0]
from model_ed_v821 import unit
calls=0
def charge():
    global calls
    guard();calls+=1;assert calls<=plan['max_calls']
class Split(Binder):
    def encode(self,h,mask):
        charge()
        if self.mode=='normal':return super().encode(h,mask)
        if self.mode=='both':
            # Segment before WSD adjustment. Frozen backbone h stays fully contextualized.
            hs=h[mask];spans=self.spans
            length=max(map(len,spans))
            loc=torch.zeros(len(spans),length,dtype=torch.long)
            valid=torch.zeros_like(loc,dtype=torch.bool)
            for i,t in enumerate(spans):
                loc[i,:len(t)]=t;valid[i,:len(t)]=True
            out=super().encode(hs[loc],valid)
            restore=[]
            for v in out:
                buf=v.new_zeros((*mask.shape,v.size(-1)))
                buf[mask]=v[valid]
                restore.append(buf)
            return tuple(restore)
        q,kp,kc,ix,mass,lex,ctx=super().encode(h,mask)
        if self.mode=='kc':
            # Restrict just the write->read kernel, maintaining the same values and query.
            rho=torch.zeros((*mask.shape,1024)).scatter_(2,ix,mass)
            z=torch.zeros_like(q[mask])
            x=q[mask];r=rho[mask]
            for t in self.spans:
                v=r[t]
                z[t]=unit(v@((v.T@x[t])/v.sum(0).clamp_min(1.e-6)[:,None]))
            kc[mask]=z
        elif self.mode=='no_kc':kc=torch.zeros_like(kc)
        else:raise ValueError(self.mode)
        return q,kp,kc,ix,mass,lex,ctx
net=Split(load(plan['parent'])['model'],'usage').eval()
net.load_state_dict(load(D/'usage_288.pt')['model'],strict=True)
net.requires_grad_(False)
before={k:t.clone()for k,t in net.state_dict().items()}
read0=lambda i:Path(f'research/artifacts/ed_v{i}_dec16')
f=np.load(read0(865)/'pred.npz')
s=np.load(read0(866)/'pred.npz')
support,off=s['support'],s['offsets']
assert np.array_equal(off,f['offsets'])
rows=read(plan['input'])+read(plan['new_input'])+read(plan['readings'])[512:]
assert len(rows)==2834 and len(support)==81521
assert np.array_equal(off,np.cumsum([0]+list(map(len,rows))))
select=f['form']>.5
# rank-64 projector ||xP||^2 / ||x||^2 = 1 precisely on the written span.
# Absolute tolerance for floating-point computations; support alone supplies no category.
valid=support>=1-1.e-6
seg=np.searchsorted(s['bounds'],np.arange(len(support)),side='right')
features=np.concatenate([np.load(plan[k])['h'][skip:] for k,skip in [('features',0),('extra',0),('fresh',3840)]])
assert features.shape==(81521,1536)
tt=torch.from_numpy(np.concatenate(rows)).long()
g=torch.cat([torch.from_numpy(features),table[tt].half()],1)
del tt,features
indices=[i for i in range(len(rows))if (960<=i<1782 or i>=2358) and select[off[i]:off[i+1]].any()]
assert len(indices)<=1300
order=sorted(indices,key=lambda i:len(rows[i]))
modes=['edge','interaction','position','first','last','reverse','no_kc']
outputs={k:np.full(len(select),-1,dtype=int) for k in modes}
seen=np.zeros(len(select),dtype=int)
def compute(ids):
    charge()
    # Work at sentence granularity for the upper reader, preserving full text hidden values.
    N=max(len(rows[i])for i in ids)
    mask=torch.arange(N)[None,:]<torch.tensor([len(rows[i])for i in ids])[:,None]
    dst=(torch.tensor(off[ids])[:,None]+torch.arange(N)[None,:]).masked_fill(~mask,0)
    lo=0;net.spans=[]
    for i in ids:
        start0=lo
        for u in rows[i]:
            lo+=1
            if u in [13,30,0]:net.spans.append(torch.arange(start0,lo));start0=lo
        if start0<lo:net.spans.append(torch.arange(start0,lo))
    net.mode='both'
    _,kp,kc,*_=net.encode(g[dst],mask)
    def affinity(x):
        charge()
        z=unit(x)
        return 2*unit(net.dep(z))@unit(net.gov(z)).transpose(1,2)
    affinity0=affinity(kp+kc)
    erased=affinity(kp)
    i=torch.arange(N)
    gap=i[None,:]-i[:,None]
    pos=net.biaspos(gap.clamp(-16,16)+16).squeeze(-1)-.5*gap.abs()
    ret=[]
    for r,k in enumerate(ids):
        lo=off[k];hi=off[k+1]
        for q in np.flatnonzero(select[lo:hi]):
            q0=lo+q
            cand=np.flatnonzero(valid[lo:hi]&(seg[lo:hi]==seg[q0]))
            cand=cand[cand!=q]
            if not len(cand):
                ret.append((q0,[-1]*len(modes)));continue
            learned=affinity0[r,q,cand];prior=pos[q,cand]
            no=erased[r,q,cand]
            assert all(torch.isfinite(z).all()for z in [learned,prior,no])
            choice=[int(cand[int(v.argmax())])+int(lo) for v in [learned+prior,learned,prior,-torch.tensor(cand),torch.tensor(cand),-learned,no]]
            ret.append((q0,choice))
    return ret
# Max 28 groups plus replay, 4 calls/group incl. nested encode.
assert math.ceil(len(order)/48)*4+4<=128
for j in range(0,len(order),48):
    guard()
    out=compute(order[j:j+48])
    if j==0:assert out==compute(order[j:j+48])
    for q0,choice in out:
        seen[q0]+=1
        for name,value in zip(modes,choice):outputs[name][q0]=value
assert seen.max()==1 and seen.sum()==select[off[960]:off[1782]].sum()+select[off[2358]:].sum()
pred=dict(offsets=off,valid=valid,seen=seen)
for name,where in outputs.items():
    pred[name+'_pos']=where
    for variant in ['usage','mixed','inverse']:
        z=f[variant+'_margin'][np.maximum(where,0)]
        pred[name+'_'+variant]=np.where(where>=0,f['prototypes'][(z<0).astype(int)],f['base'])
with (root/'pred.npz').open('xb')as fp:np.savez(fp,**pred)
assert all(torch.equal(t,before[k])for k,t in net.state_dict().items())
assert all(sha(f)==v for f,v in plan['files'].items())
guard()
assert not torch.cuda.is_initialized()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,updates=0,rows=len(indices),pred=sha(root/'pred.npz'))))
print('CPU_PREFLIGHT_PASS')
