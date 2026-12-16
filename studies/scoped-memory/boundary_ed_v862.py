"""V862. Boundary intervention in Kc only vs both membership adjustment and Kc."""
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
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==180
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
def read(f):return json.loads(f.read_bytes())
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
modes=['normal','kc','both','no_kc']
def extract(rows,ff,which,group,skip=0):
    guard()
    lens=list(map(len,rows));off=np.cumsum([0]+lens)
    assert np.array_equal(off,ff['offsets'][skip:]-ff['offsets'][skip])
    ids=torch.tensor(sum(rows,[]))
    x=torch.cat([torch.from_numpy(ff['h'][ff['offsets'][skip]:]),table[ids].half()],1)
    assert len(ids)==len(x)
    order=sorted(range(len(rows)),key=lens.__getitem__)
    result={}
    for mode in modes:
        net.mode=mode
        arrays={};mark=np.zeros(len(ids),dtype='int8')
        for j in range(0,len(rows),group):
            guard()
            ii=order[j:j+group]
            r=torch.arange(lens[ii[-1]])[None,:]
            mask=r<torch.tensor(lens)[ii,None]
            dst=(torch.tensor(off[ii])[:,None]+r).masked_fill(~mask,0)
            ix=dst[mask];mark[ix.numpy()]+=1
            spans=[];lo=0
            for i in ii:
                left=lo
                for t in rows[i]:
                    lo+=1
                    if t in [13,30,0]:
                        spans.append(torch.arange(left,lo));left=lo
                if left<lo:spans.append(torch.arange(left,lo))
            assert torch.equal(torch.cat(spans),torch.arange(len(ix)))
            net.spans=spans
            def collect():
                if which=='sense':
                    _,kp,kc,*_=net.encode(x[dst],mask)
                    charge()
                    return dict(kp=kp[mask],kc=kc[mask],score=net.decode(kp[mask]+kc[mask]))
                charge()
                noun,edge,gate,code,msg,*_=net(x[dst],mask)
                return dict(verb=code[mask],gate=gate[mask],noun=noun[mask],link=edge.argmax(-1)[mask])
            y=collect()
            if j==0 and mode=='both':
                again=collect()
                assert all(torch.equal(again[k],v)for k,v in y.items())
            for k,v in y.items():
                assert v.isfinite().all()
                if k not in arrays:arrays[k]=v.new_empty((len(ids),*v.shape[1:]))
                arrays[k][ix]=v
        assert (mark==1).all()
        if which=='edit':
            pred=torch.from_numpy(np.load(D/'base.npy')[-len(ids):].astype(np.int64))
            active=(arrays['gate']>0).nonzero().flatten()
            assert len(active)<=896
            for select in active.split(64):
                charge()
                pred[select]=vocabulary(arrays['verb'][select],table).argmax(1)
            arrays['pred']=pred
            del arrays['verb']
        result.update({mode+'_'+k:v.numpy()for k,v in arrays.items()})
    return dict(**result,offsets=off)
# 4 modes x (4 batches x 2 + 11 batches x 2 + <=16 lexical calls) + 2x2 replay = 188 max;
# restrict active rows to <= 896 via budget, 4 x 44 +4 = 180.
senses=extract(read(Path(plan['double'])),np.load(plan['second']),'sense',32)
guard()
edits=extract(read(A/'inputs.json')[512:],np.load(plan['fresh']),'edit',16,512)
old=np.load(plan['second'])['balanced']
orig=np.load(D/'usage.npz')
assert np.array_equal(senses['normal_score'].argmax(-1),old.argmax(-1))
assert np.array_equal(edits['normal_pred'],orig['pred'][-8400:])
assert np.array_equal(edits['normal_link'][np.array(sum(read(A/'inputs.json')[512:],[]))==5060],orig['arg'][-8400:][np.array(sum(read(A/'inputs.json')[512:],[]))==5060])
assert np.allclose(senses['normal_kp'],senses['kc_kp'],atol=1e-6)
assert all(torch.equal(t,before[k])for k,t in net.state_dict().items())
assert all(sha(f)==v for f,v in plan['files'].items())
guard()
hashes={}
for name,o in [('sense',senses),('edits',edits)]:
    f=root/(name+'.npz')
    with f.open('xb')as fd:np.savez(fd,**o)
    hashes[name]=sha(f)
assert not torch.cuda.is_initialized()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,updates=0,outputs=hashes)))
print('CPU_PREFLIGHT_PASS')
