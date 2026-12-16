"""V859. Offline contextual memory readouts. Frozen E. TRAIN fits, no DEV adaptation."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from collections import Counter,defaultdict
import itertools
read=lambda f:json.loads(Path(f).read_bytes())
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
ctx=[np.load(a(858)/(tag+'.npz'),allow_pickle=False)for tag in ['normal','paired']]
offsets=[z['offsets']for z in ctx]
end=offsets[0][2436]
boundary=offsets[0][-1]
off=np.concatenate([offsets[0],offsets[1][1:]+boundary])
assert end==44560 and boundary==51094 and off[-1]==57758
def data(k):return torch.from_numpy(np.concatenate([z[k]for z in ctx]))
kp,kc,peer,base=[data(k)for k in ['kp','kc','peer','ref']]
T=read(a(817)/'train.json')
assert len(T)==9204 and all(i<2436 and j<off[i+1]-off[i] and 0<=y<40 for i,j,y in T)
positions=torch.tensor([off[i]+j for i,j,_ in T])
assert len(set(positions.tolist()))==9204 and int(positions.max())<end
Y=F.one_hot(torch.tensor([y for _,_,y in T]),num_classes=40).double()
guard()
# Fuzzy local reads, same anchor value space and sentence reset. No token ID or label input.
def unit(x):return F.normalize(x,dim=-1)
z=unit(kp+kc)
def directional(z,off):
    M=torch.arange(len(z))
    sentence=torch.repeat_interleave(torch.arange(len(off)-1),torch.tensor(np.diff(off)))
    def move(k):
        j=(M+k).clamp(0,len(z)-1)
        return z[j]*((sentence[M]==sentence[j])&(M+k==j))[:,None]
    out=[]
    for side in (-1,1):
        near=move(side)
        far=unit(sum(move(side*i)/i for i in [2,3,4,5]))
        out.extend([near,far])
    return torch.cat(out,1)
b=directional(z,off)
# Check batch isolation, both directions, exact CPU replay.
for j in [0,2435,2436,3047,3048,3175]:
    l,r=off[j:j+2]
    assert torch.equal(directional(z[l:r],[0,r-l]),b[l:r])
guard()
def solve(x,targets,lam):
    global solves
    guard();solves+=1;assert solves<=12
    g=x.T@x
    g.diagonal().add_(lam)
    return torch.linalg.solve(g,x.T@targets)
def apply(x,B,mu,avg):
    return (x-mu)@B+avg
params={};solves=0
def fit(name,x):
    t=x[positions].double()
    mu=t.mean(0);avg=Y.mean(0)
    B=solve(t-mu,Y-avg,2.)
    params[name]=[B.float(),mu.float(),avg.float()]
    return apply(x[end:],*params[name])
outputs={'V821':base[end:]}
# Baselines use the same estimator, ridge and training symbols throughout.
for name,x in [('persistent',kp),('memory',kc),('same_anchor_others',peer),('both',z),('adjacent',b)]:
    outputs[name]=fit(name,x)
def combine(z,b):
    return torch.cat([z,b*.50],1)
outputs['local']=fit('local',combine(z,b))
# Remove neighbors, swap left/right, or weaken associations during inference only.
outputs['zero']=apply(combine(z[end:],torch.zeros_like(b[end:])),*params['local'])
outputs['mirror']=apply(combine(z[end:],b[end:].roll(256,1)),*params['local'])
gen=torch.Generator().manual_seed(859)
j=torch.randperm(len(b)-end,generator=gen)
outputs['permute']=apply(combine(z[end:],b[end:][j]),*params['local'])
guard()
# Nonlinear lexical-context interaction without consulting a word index.
# TensorSketch-style fixed random product, TRAIN-only closed form.
rz=torch.randn(128,768,generator=gen)
rb=torch.randn(512,768,generator=gen)
def mix(z,b):
    return torch.cat([combine(z,b),unit((z@rz)*(b@rb))],1)
outputs['interact']=fit('interact',mix(z,b))
outputs['interact_zero']=apply(mix(z[end:],torch.zeros_like(b[end:])),*params['interact'])
outputs['interact_mirror']=apply(mix(z[end:],b[end:].roll(256,1)),*params['interact'])
assert solves==7 and all(p.isfinite().all() and p.shape==(13198,40)for p in outputs.values())
guard()
# Read evaluation tags and selected positions only AFTER all model outputs exist.
g=read(a(817)/'gold.json')
classes=g['classes']
hits=[];gt=[];traincheck=[];seen=set()
for i,row in enumerate(g['rows']):
    for u,v,word,l,y in row['hits']:
        if i<2436:
            traincheck.append([i,v,classes.index(y)]);seen.add(l)
        else:
            hits.append([off[i]+v-end,row['doc'],word,l,tuple(row['ids'][u:v+1]),y])
            gt.append(classes.index(y)if y in classes else -1)
assert traincheck==T and len(hits)==1294
Yd=np.array(gt)
ix=np.array([h[0]for h in hits])
new=np.array([i for i,h in enumerate(hits[:1118])if h[3]not in seen])
groups=defaultdict(list)
for i,h in enumerate(hits[:1118]):groups[(h[4],h[5][0])].append(i)
pairs=[]
for seq in groups.values():
    for i,k in itertools.combinations(seq,2):
        if Yd[i]!=Yd[k] and hits[i][1]!=hits[k][1]:
            pairs.append((i,k));break
assert len(pairs)==47 and len(new)==152
dual=read(a(823)/'labels.json')
loc=np.array([[off[i+3048]+j-end for j in row[5]]for i,row in enumerate(dual)])
truth=np.array([[classes.index(tag)for tag in row[6]]for row in dual])
assert loc.shape==truth.shape==(128,2)and np.array_equal(truth[0::2],truth[1::2,::-1])
assert all(u[1:4]==v[1:4] and u[4]==0 and v[4]==1 for u,v in zip(dual[::2],dual[1::2]))
own=data('own').numpy().flatten()[end:]
others=data('support').numpy().flatten()[end:]
def inspect(ix):
    return dict(n=int(ix.size),mean=float(own[ix].mean()),median=float(np.median(own[ix])),no_peer=int((others[ix]==0).sum()))
metrics=dict(web=inspect(ix[:1118]),dual=inspect(loc),conditions={})
old=np.load('runs/ed_v821_dec16/balanced_510.npz')['pred'][:1294]
dualold=np.load('runs/ed_v824_dec16/features.npz')['balanced']
assert np.array_equal(old.argmax(1),outputs['V821'][ix].argmax(1).numpy())
assert np.array_equal(dualold.argmax(1),outputs['V821'][-6664:].argmax(1).numpy())
metrics['max_diff']=[float(np.abs(old-outputs['V821'][ix].numpy()).max()),float(np.abs(dualold-outputs['V821'][-6664:].numpy()).max())]
for tag,p in outputs.items():
    v=p.argmax(1).numpy(); c=v[ix]==Yd
    ok=(v[loc]==truth).all(1)
    both=ok.reshape(-1,2).all(1)
    metrics['conditions'][tag]=dict(web=int(c[:1118].sum()),unseen=int(c[new].sum()),
        pairs=int(c[np.array(pairs)].all(1).sum()),authored=int(c[1118:1166].sum()),
        same_row=int(ok.sum()),both_orders=int(both.sum()),short=int(both[::2].sum()),long=int(both[1::2].sum()),
        byword={dual[i][1]:int(both[i//2:i//2+8].sum())for i in range(0,128,16)})
guard()
assert not torch.cuda.is_initialized()
with (root/'aggregate.json').open('x')as f:json.dump(metrics,f,indent=1)
with (root/'logits.npz').open('xb')as f:np.savez(f,**{k:v.numpy()for k,v in outputs.items()})
with (root/'maps.pt').open('xb')as f:torch.save(dict(fits=params,rz=rz,rb=rb),f)
saved=torch.load(root/'maps.pt',map_location='cpu',weights_only=True)
assert torch.equal(apply(combine(z[end:],b[end:]),*saved['fits']['local']),outputs['local'])
assert all(sha(f)==v for f,v in plan['files'].items())
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,updates=0,solves=solves,logits=sha(root/'logits.npz'),maps=sha(root/'maps.pt'),summary=sha(root/'aggregate.json'))))
print('CPU_PREFLIGHT_PASS')
