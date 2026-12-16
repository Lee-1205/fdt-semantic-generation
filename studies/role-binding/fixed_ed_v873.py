"""V873. Fixed scope, projected candidates and role controls. No target access."""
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
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==440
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
R=lambda i:Path('research/artifacts/ed_v%d_dec16'%i)
p=load(R(866)/'projection.pt')['projection']
beta=load(R(865)/'contrast.pt')['beta']
coef=load(R(863)/'eligibility.pt')['coef']
rows=sum([read(f)for f in plan['inputs']],[])
F0=np.load(plan['fresh'])
h=F0['h']
u=F0['packet']
off=F0['offsets']
assert np.array_equal(off,np.cumsum([0]+list(map(len,rows))))
n=len(h)
assert n==75920 and off[1824]==74000
base=F0['emitted']
def decode():
    charge()
    code=net.express(torch.eye(3)[:2])
    charge()
    return vocabulary(code,table).argmax(-1).numpy()
labels=decode()
assert np.array_equal(labels,decode()) and labels[0]!=labels[1]
packet=torch.from_numpy(u)
charge()
form=(torch.cat([unit(packet[:,:128]),unit(packet[:,128:])],1).double()@coef).numpy()
ids=torch.tensor(np.concatenate(rows))
# Static lexical encoder shared by every condition. Per-occurrence computation, no key lookup by role.
charge()
x=table[ids].half()
modes={}
for k in ('usage','mixed','inverse'):
    state=load(D/(k+'_288.pt'))['model']
    assert all(torch.equal(t,state[key])for key,t in before.items() if key.split('.')[0] in ('form','K','mlp','res','q'))
    modes[k]=state['context_values']
support=np.zeros(n)
direction={k:np.zeros(n)for k in modes}
for b in range(0,n,4096):
    charge()
    ix,mass=net.static(x[b:b+4096])
    y=torch.zeros(len(ix),1024,dtype=torch.float64).scatter_(1,ix,mass.double())
    charge()
    support[b:b+len(ix)]=((unit(y)@p)*unit(y)).sum(1).numpy()
    for name,values in modes.items():
        charge()
        signal=(mass[:,None,:]@values[ix]).squeeze(1)
        direction[name][b:b+len(ix)]=(signal.double()@beta).numpy()
valid=support>=1-1.e-6
select=form>.5
bounds=np.unique(np.r_[off,np.flatnonzero(np.isin(ids.numpy(),[13,30,0]))+1])
segments=np.searchsorted(bounds,np.arange(n),side='right')
g=torch.cat([torch.from_numpy(h),x],1)
del x,h,ids
net.mode='both'
out={name:np.full(n,-1,np.int64)for name in ['edge','position','interaction','no_kc','unscoped']}
features=torch.zeros(n,256)
def process(ii):
    lens=np.diff(off)[ii]
    r=torch.arange(max(lens))[None,:]
    mask=r<torch.tensor(lens)[:,None]
    dst=(torch.tensor(off[ii])[:,None]+r).masked_fill(~mask,0)
    dst0=dst[mask]
    st=segments[dst0.numpy()]
    edges=np.r_[0,np.flatnonzero(st[:-1]!=st[1:])+1,len(st)]
    net.spans=[torch.arange(l,q)for l,q in zip(edges,edges[1:])]
    _,kp,kc,*_=net.encode(g[dst],mask)
    return dst0,torch.cat([kp[mask],kc[mask]],1)
order=sorted(range(len(rows)),key=lambda i:len(rows[i]))
at=0;written=np.zeros(n,dtype=int)
while at<len(order):
    last=at+1
    while last<len(order)and last-at<96 and (last+1-at)*len(rows[order[last]])<=4096:last+=1
    sample=order[at:last]
    idx,vals=process(sample)
    if at==0:
        idx1,vals1=process(sample)
        assert torch.equal(vals,vals1) and torch.equal(idx,idx1)
    features[idx]=vals;written[idx.numpy()]+=1
    at=last
assert (written==1).all()
def vectors(z):
    charge()
    return unit(net.dep(unit(z))),unit(net.gov(unit(z)))
kp,kc=features.chunk(2,dim=-1)
L,G=vectors(kp+kc)
L0,G0=vectors(kp)
charge()
bias=net.biaspos(torch.arange(33)).view(-1)
def rank(i,c):
    gap=torch.tensor(c-i)
    prior=bias[16+gap.clamp(-16,16)]-.5*gap.abs()
    sim=2*G[c]@L[i]
    erased=2*G0[c]@L0[i]
    return [int(c[int(z.argmax())]) for z in (sim+prior,prior,sim,erased)]
for lo,hi in zip(off,off[1:]):
    local=np.flatnonzero(valid[lo:hi])+lo
    for j in np.flatnonzero(select[lo:hi])+lo:
        c=local[local!=j]
        if not len(c):continue
        out['unscoped'][j]=rank(j,c)[2]
        c=c[segments[c]==segments[j]]
        if not len(c):continue
        for key,z in zip(['edge','position','interaction','no_kc'],rank(j,c)):out[key][j]=z
guard()
trace=dict(offsets=off,bounds=bounds,base=base,valid=valid,form=form,support=support,prototypes=labels)
for name,z in direction.items():trace[name+'_margin']=z
for key,idx in out.items():
    trace[key+'_pos']=idx
    for name,z in direction.items():
        trace[key+'_'+name]=np.where(idx<0,base,labels[(z[idx.clip(min=0)]<0).astype(int)])
assert all(np.isfinite(y).all()for y in trace.values())
assert torch.isfinite(features).all()
with (root/'pred.npz').open('xb')as fp:np.savez(fp,**trace)
with (root/'upper.npy').open('xb')as fp:np.save(fp,features.numpy())
assert all(torch.equal(t,before[k])for k,t in net.state_dict().items())
assert all(sha(f)==v for f,v in plan['files'].items())
guard()
assert not torch.cuda.is_initialized()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,updates=0,pred=sha(root/'pred.npz'),features=sha(root/'upper.npy'))))
print('CPU_PREFLIGHT_PASS')
