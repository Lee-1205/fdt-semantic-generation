"""V847. Local, post hoc interventions in saved V841 states. No updates or source encoding."""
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
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==6
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
D=Path('runs/ed_v841_dec16')
A=Path('research/artifacts/ed_v839_dec16')
X=json.loads((A/'inputs.json').read_bytes())
off=np.cumsum([0]+list(map(len,X)))
T=json.loads((A/'score.json').read_bytes())
data=np.load(D/'linked.npz')
z=data['packet']
ck=torch.load(D/'linked_288.pt',map_location='cpu',weights_only=True)
assert ck['plan']==sha(D/'plan.json') and ck['cursor']==288
param=ck['model']
def arr(a):return a.float().numpy().astype(np.float64)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def lin(k,a):return a@arr(param[k+'.weight']).T+arr(param[k+'.bias'])
def sm(x):
    u=np.exp(x-x.max(-1,keepdims=True))
    return u/u.sum(-1,keepdims=True)
src=np.array([b for b,t in enumerate(T)if t[1]==1 and t[0]in ('near','neg','pre','post')])
assert len(src)==192
# 12 blocks, each with two nouns in eight matched contexts.
E=np.array([T[b][-1]for b in src]);h,j,y=E[:,:3].T
same=np.roll(np.arange(192),-16)
opp=np.arange(192)^1
assert (y[same]==y).all()and(y[opp]!=y).all()
lens=np.array([len(X[b+960])for b in src])
assert np.array_equal(lens,lens[opp]) and np.array_equal(lens,lens[same])
r=np.arange(len(src));idx=off[src+960];where=idx+h
q=np.arange(max(lens))[None]
slots=z[idx[:,None]+q].astype(np.float64)
A1=slots[:,:,:128];B1=slots[:,:,128:]
valid=(q<lens[:,None])&(q!=h[:,None])
bias=arr(param['biaspos.weight'])[np.clip(q-h[:,None],-16,16)+16,0]
def channel(k,c):
    v=unit(k+c)
    gates=lin('dep',v[r,h])
    edge=(lin('gov',v)*gates[:,None,:]).sum(-1)*16+bias
    link=sm(np.where(valid,edge,-1.e4))
    t=v-v.mean(-1,keepdims=True)
    u=t/np.sqrt((t*t).mean(-1,keepdims=True)+1e-5)
    noun=sm(lin('noun.1',u*arr(param['noun.0.weight'])+arr(param['noun.0.bias'])))
    return (link[:,:,None]*noun).sum(1),link[r,j],noun[r,j]
table=torch.load(Path(plan['base']),weights_only=True,map_location='cpu',mmap=True)['table'][0]
assert table.shape==(199998,128) and table.dtype==torch.bfloat16
calls=0
def emit(x):
    global calls
    guard();assert calls<plan['max_calls'];calls+=1
    zz=torch.from_numpy(x).float()
    u=F.normalize(F.linear(zz,param['language.weight'],param['language.bias']),dim=-1)
    return (u.bfloat16()@table.T).argmax(-1).numpy()
orig=data['channel'][where].astype(float)
old=data['candidate'][where];gate=data['gate'][where,0]>0
assert gate.sum()==189
actual=data['pred'][where]
assert np.array_equal(old[gate],actual[gate])
out={};ys=[]
for mode in ['replay','same','Kp','Kc','both','control']:
    guard()
    a1=A1.copy();b1=B1.copy()
    if mode=='control':
        # Swap the article vector with its counterpart in the matched sentence.
        a1[r,j-1]=A1[opp,j[opp]-1];b1[r,j-1]=B1[opp,j[opp]-1]
    else:
        donor=same if mode=='same'else opp
        if mode in ('same','Kp','both'):a1[r,j]=A1[donor,j[donor]]
        if mode in ('same','Kc','both'):b1[r,j]=B1[donor,j[donor]]
    ch,L,noun=channel(a1,b1)
    assert np.isfinite(ch).all()and np.allclose(ch.sum(-1),1)
    pred=emit(ch);ys.append(pred)
    actual_pred=np.where(gate,pred,actual)
    good=actual==E[:,-1]
    other=E[opp,-1]
    if mode=='replay':
        residual=float(abs(ch-orig).max())
        assert residual<1e-4
    out[mode]=dict(n=len(y),original=int(good.sum()),activated=int(gate.sum()),changed=int((actual!=actual_pred).sum()),candidate_changed=int((old!=pred).sum()),correct_to_other=int((good&(actual_pred==other)).sum()),
        still_correct=int((good&(actual_pred==actual)).sum()),noun_to_other=int((noun.argmax(1)==y[opp]).sum()),
        link=float(L.mean()),same_as_gpu=int((old==pred).sum()),right=int((actual_pred==E[:,-1]).sum()))
    print(mode,out[mode])
guard()
assert calls==6 and not torch.cuda.is_initialized()
assert np.array_equal(ys[0],old)
rec=dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,measured=out,residual=residual,updates=0)
with (root/'rows.json').open('x')as f:json.dump([src.tolist(),old.tolist(),gate.tolist(),actual.tolist()]+[p.tolist()for p in ys],f)
print('CPU_PREFLIGHT_REPORT '+json.dumps(rec));print('CPU_PREFLIGHT_PASS')
