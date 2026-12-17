"""V1161. Read fixed V1160 inputs using frozen CPU V1146. 34 batches repeated with reversed packing and one polarity projection. No labels."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==69 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from event_ed_v1115 import states,language
from pool_ed_v1139 import family
from packet_ed_v1150 import packets
from read_ed_v1147 import binding
from order_ed_v1155 import encode_modes,polarity
from model_ed_v1146 import Binding,predict
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1158)
torch.use_deterministic_algorithms(True)
f=Path('runs/ed_v1146_dec17/tree_1932.pt')
assert sha(f)=='f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048'
state=torch.load(f,weights_only=True,map_location='cpu')
assert state['cursor']==1932 and state['arm']=='tree'
net=Binding('tree').eval().requires_grad_(False)
net.load_state_dict(state['model'],strict=True)
lines=read(1157,'source')
assert len(lines)==1088 and sum(map(len,lines))==10848
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
B=load(1113,'bank')['B']
z=dict(load(1160,'fixed'));o=z['o'];X=language(states(z,B,guard))
assert np.array_equal(np.diff(o),list(map(len,lines))) and X.shape==(10848,337)
extra=np.zeros((len(X),192),'f')
pool=load(1140,'pool')['P'];add={w:i for i,w in enumerate(read(1140,'keys'))}
for i,w in enumerate(family(lines,z['g'],g,guard)):
    if w in add and not X[i,:192].any():extra[i]=pool[add[w]]
assert not set(w.lower()for sent in lines for w in sent)&{v[0]for v in read(1150,'aliases')}
guard();calls=0
@torch.inference_mode()
def predict_all(ids):
    global calls
    size=np.diff(o)
    result={}
    for j in range(0,len(ids),32):
        guard()
        row=ids[j:j+32];n=size[row].max()
        data=np.zeros((len(row),n,337),'f')
        for a,t in enumerate(row):data[a,:size[t]]=X[o[t]:o[t+1]]
        mask=np.arange(n)[None,:]<size[row,None]
        idx=np.concatenate([np.arange(o[t],o[t+1])for t in row])
        m=torch.from_numpy(mask)
        calls+=1;assert calls<=68
        y=predict(net(torch.from_numpy(data),m),m)
        for k,v in y.items():
            w=v.numpy();assert np.isfinite(w).all()
            if k not in result:result[k]=np.empty((len(X),)+w.shape[1:],dtype=w.dtype)
            result[k][idx]=w
    return result
ids=np.argsort(np.diff(o),kind='stable')
a=predict_all(ids);b=predict_all(ids[::-1])
assert calls==68
for key in a:
    if a[key].dtype.kind=='f':assert np.allclose(a[key],b[key],atol=.0001)
    else:assert np.array_equal(a[key],b[key])
h=binding(a,o);assert np.array_equal(h,binding(b,o))
off,k,site=packets(h,o,a['parent'],a['rel'],read(1144,'classes')['rel'])
assert all(np.all((site[l:r]>=o[s])&(site[l:r]<o[s+1]))for s,l,r in zip(h[:,0],off,off[1:]))
model=dict(load(1155,'learned'))
neg=polarity(X[site],model)
modes=encode_modes(off,k,site,neg)
save('packet',pack=X[site],backup=extra[site],kind=k,offset=off,neg=neg,modes=modes)
save('audit',site=site,h=h,o=o,**a,**{j:z[j]for j in ('g','p','pw','c','cw')})
assert all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
assert not torch.cuda.is_initialized()
record('scope',dict(rows=len(lines),predicted_events=len(h),predicted_components=len(k),reversed_discrete_identical=True,role_batches=calls,channels=0,polarity=1,exact=False,denoise=False,updates=0))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=69,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
