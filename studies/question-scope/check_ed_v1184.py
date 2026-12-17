"""V1184. Diagnostic intervention on grammar coordinates only. Freeze fuzzy channels and compare raw evidence without changing thresholds."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==0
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

from lexical_ed_v1166 import lookup,boundaries
from residual_ed_v1165 import project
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


from collections import Counter
g=read(1094,'grammar');T=g['tags']
B=load(1113,'bank')['B'];w=read(1178,'source');q=dict(load(1179,'numerical'))
o=q['o'];seg=load(1179,'after_audit')['cuts']
assert (np.diff(o)==list(map(len,w))).all()
X=language(states(q,B,guard))
# Diagnostic subset includes ALL single-sentence inputs under 16 words.
# No labels of role, POS, or question type are available during inference.
sel=np.flatnonzero(np.diff(o)<16)
assert len(sel)==448 and set(seg)-set(o) and all(np.searchsorted(seg,o[s+1])-np.searchsorted(seg,o[s])==1 for s in sel)
ids=np.concatenate([np.arange(o[s],o[s+1])for s in sel])
size=np.diff(o)[sel];oo=np.r_[0,np.cumsum(size)]
u=X[ids];x=np.array([i>0 and tok.istitle()and tok.lower()not in g['seen']for s in sel for i,tok in enumerate(w[s])])
tags=q['g'][ids];candidates=np.flatnonzero(x & (tags!=T.index('NNP')))
assert len(candidates)>0
arms={}
for key,gram in [('base',None),('name','NNP'),('noun','NN'),('adverb','RB')]:
    Y=u.copy()
    if gram:
        Y[x,192:241]=.65*np.eye(49,dtype='f')[T.index(gram)]
    assert np.array_equal(Y[:,:192],u[:,:192])and np.array_equal(Y[:,241:],u[:,241:])
    mask=np.arange(size.max())[None,:]<size[:,None]
    data=np.zeros((*mask.shape,337),'f');data[mask]=Y
    guard()
    with torch.inference_mode():out=predict(net(torch.from_numpy(data),torch.from_numpy(mask)),torch.from_numpy(mask))
    r={k:a.numpy()for k,a in out.items()}
    assert all(np.isfinite(v).all()for v in r.values())
    h=binding(r,oo)
    save(key,H=h,**r)
    arms[key]=len(h)
assert not torch.cuda.is_initialized()and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
save('audit',original=ids,rows=sel,intervene=x,offset=oo,tags=tags)
# Inspect how often the old order table votes for exceptional scope in modal questions.
fit=load(1155,'learned');S=fit['stats'];k=np.array([0,1,2,13,15,15,21])
from order_ed_v1155 import arrange
z=np.array([0,0,0,0,0,1,0],bool);m=np.array([1,0,1],bool)
old=load(1150,'layout')['above']
ranking=arrange(k,z,m,S,old)
tg=read(1093,'train_tags')
a=Counter()
for s in tg:
    for i,(_,t) in enumerate(s[:-1]):
        if t=='MD':
            a['MD']+=1
            if i==0 or s[i-1][1]=='WRB':
                a['inverted_hint']+=1
                a[s[i+1][1]]+=1
record('counts',dict(rows=len(sel),arms=arms,n=int(x.sum()),diff=int(len(candidates)),order=ranking.tolist(),
        modals=a,counts=S[:,[0,46],[46,0]].tolist()))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=12,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
