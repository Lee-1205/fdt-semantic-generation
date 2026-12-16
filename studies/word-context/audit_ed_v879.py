"""V879. Audit all saved checkpoints and construct linear and count baselines. No evaluation labels."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==3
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
def run(v):return Path('runs/ed_v%d_dec16'%v)
from model_ed_v821 import batches
guard()
torch.set_num_threads(2)
inputs=read(a(817)/'inputs.json')
training=read(a(817)/'train.json')
assert len(training)==9204
assert all(i<2436 and j<len(inputs[i]) and 0<=k<40 for i,j,k in training)
pos=np.cumsum([0]+list(map(len,inputs)))
X=torch.tensor(np.concatenate(inputs))
offset=torch.tensor(pos)
take=torch.tensor([pos[i]+j for i,j,k in training])
y=torch.tensor([k for i,j,k in training])
assert len(set(take.tolist()))==9204 and int(take.max())<44560
Y=F.one_hot(y,40).double()
train_base=np.load(plan['codec_train'],mmap_mode='r')
assert train_base.shape==(24304,169,4)
train_set={tuple(j[j>=0].tolist())for j in train_base[:,:,0]}
assert sum(tuple(q)in train_set for q in inputs[:2436])==2436
assert not any(tuple(q)in train_set for q in inputs[2436:2872])
table=torch.load(plan['base'],weights_only=True,map_location='cpu',mmap=True)['table'][0]
E=F.normalize(table[X].double())
guard()
def shift(x,step):
    i=torch.arange(len(x))
    row=torch.bucketize(i,offset[1:],right=True)
    j=(i+step).clamp(0,len(x)-1)
    return x[j]*((row[j]==row)&(i+step==j))[:,None]
def window(x):
    return torch.cat([shift(x,j)for j in [-1,1,-2,2]]+[sum(shift(x,j*d)for j in range(3,7))*.5 for d in [-1,1]],1)
trainwindow=window(E[:44560])
assert torch.equal(trainwindow[:pos[1]],window(E[:pos[1]]))
# CPU-only control scores; learn on TRAIN rows only. Evaluate every development token, then select.
out={};fits={};solves=0
def linear(key,train,test):
    global solves
    solves+=1
    guard()
    assert solves<=3
    z=F.normalize(train[take])
    B=z.T@z
    B.diagonal().add_(1.)
    rhs=z.T@Y
    W=torch.linalg.solve(B,rhs)
    assert (B@W-rhs).abs().max()<1e-7
    fits[key]=W
    decision=F.normalize(test)@W
    assert decision.isfinite().all()
    out[key]=decision.float().numpy()
stop=int(pos[2872])
# No dev label, author target or position metadata in the fits.
allwindow=window(E[:stop])
assert torch.equal(allwindow[:44560],trainwindow)
linear('form',E[:44560],E[44560:stop])
linear('neighbors',trainwindow,allwindow[44560:])
del trainwindow
linear('form_neighbors',torch.cat([E[:44560]*math.sqrt(6),allwindow[:44560]],1),torch.cat([E[44560:stop]*math.sqrt(6),allwindow[44560:]],1))
del allwindow,E
guard()
words=np.array(X[:stop].tolist())
s=np.repeat(np.arange(2872),np.diff(pos[:2873]))
ii=np.arange(stop)
base=np.bincount(y.numpy(),minlength=40).astype(float)
prior=base/base.sum()
out['majority']=np.broadcast_to(prior,(stop-44560,40)).copy()
def neighborhood(k):
    j=np.clip(ii+k,0,len(ii)-1)
    return np.where((s[ii]==s[j])&(j==ii+k),words[j],-1)
def conditional(k):
    v=neighborhood(k)
    count=defaultdict(lambda:np.zeros(40))
    for t,l in zip(v[take.numpy()],y.tolist()):count[int(t)][l]+=1
    hits=np.stack([count[int(t)]for t in v[44560:]])
    return hits.sum(1,keepdims=True),(hits+3*prior)/(hits.sum(1,keepdims=True)+3)
c,unigram=conditional(0)
nb=sum(conditional(k)[1]/abs(k) for k in (-1,1,-2,2,-3,3))/(2*(1+.5+1/3))
out.update(local_counts=nb,lexical_counts=unigram,backoff=(unigram*c+3*nb)/(c+3))
assert all(v.shape==(stop-44560,40)and np.isfinite(v).all()for v in out.values())
guard()
path=root/'linear.pt'
with path.open('xb')as fp:torch.save(fits,fp)
assert all(torch.equal(fits[k],v) for k,v in torch.load(path,map_location='cpu',weights_only=True).items())
with (root/'baselines.npz').open('xb')as fp:np.savez(fp,**out)
assert all(np.array_equal(out[k],np.load(root/'baselines.npz')[k])for k in out)
order=batches(list(map(len,inputs)))
assert len(order)==510 and all(sorted(sum(order[j:j+51],[]))==list(range(2436))for j in range(0,510,51))
ex=Counter(i for i,j,k in training)
snapshots={}
for v in [877,878]:
    d=run(v);p=read(d/'plan.json');report=read(d/'result.json')
    assert sha(d/'plan.json')==report['plan_SHA'] and report['updates']==2040 and report['base_updates']==0
    assert report['calls']==dict(train=2040,infer=224,probe=0,control=0) and report['rows']==97440
    assert all(sha(k)==h for k,h in p['files'].items())
    for j,arm in enumerate(p['variants']):
        last=None
        for step in [255,510]:
            guard()
            name=arm+'_'+str(step)
            f=d/(name+'.pt')
            assert sha(f)==report['exports'][f.name]
            state=torch.load(f,map_location='cpu',weights_only=True)
            assert state['step']==state['cursor']==step==len(state['history'])
            assert state['completed']==510*j+step==state['calls']['train']
            assert state['calls']['infer']==56*j+28*int(step==510)
            assert state['epoch']*51==step and state['rows']==2436*state['epoch']
            assert state['phase']=='after_update' and state['phase_step']==0
            assert state['answers']==9204*state['epoch'] and state['plan']==report['plan_SHA'] and state['order']==order
            assert state['scaler'] is None and state['dtype']=='fp32' and state['accum']==0
            assert state['arm']==arm and state['base']==p['control'] and state['features']==p['files'][p['features']]
            assert state['cpu'].numel()>0 and state['gpu'].numel()>0 and len(state['numpy'])==5 and len(state['python'])==3
            assert all(int(r[3])==sum(ex[i] for i in order[b])and all(math.isfinite(x)for x in r) and r[2]>0 for b,r in enumerate(state['history']))
            if last is not None:assert last==state['history'][:255]
            last=state['history']
            model=state['model'];opt=state['optimizer']
            assert len(opt['param_groups'])==2 and len(opt['state'])==len(model)
            assert sorted(sum(state['ownership'],[]))==sorted(model)
            for names,grp in zip(state['ownership'],opt['param_groups'],strict=True):
                for n0,k in zip(names,grp['params'],strict=True):
                    rec=opt['state'][k]
                    assert int(rec['step'])==step and model[n0].shape==rec['exp_avg'].shape==rec['exp_avg_sq'].shape
                    assert all(t.isfinite().all()for t in [model[n0],rec['exp_avg'],rec['exp_avg_sq']])
            z=d/(name+'.npz')
            assert sha(z)==report['exports'][z.name]
            u=dict(np.load(z))
            assert all(len(t)==2588 and np.isfinite(t).all() for t in u.values())
            ix=torch.tensor(u['ix'],dtype=torch.long);wt=torch.from_numpy(u['wt'])
            assert ix.shape==wt.shape==(2588,8) and torch.allclose(wt.sum(1),torch.ones(len(ix)),atol=2e-6)
            # Independent reconstruction from the saved top eight memberships and persistent values.
            def decode(x):return F.normalize(x)@F.normalize(model['cl']).T*16+model['bias']
            kp=(F.normalize(model['V'])[ix]*wt[:,:,None]).sum(1)
            gaps={key:float((decode(t)-torch.from_numpy(u[key])).abs().max())for key,t in
                [('kp',kp),('pred',torch.from_numpy(u['z'])),('query_logits',torch.from_numpy(u['query']))]}
            assert max(gaps.values())<1.e-4
            snapshots[name]=dict(steps=step,rows=state['rows'],answers=state['answers'],max_gaps=gaps,
                full=sha(f),npz=sha(z),peak_gradient=max(r[2] for r in last))
            del u,model,state,opt
guard()
assert not torch.cuda.is_initialized() and all(sha(f)==v for f,v in plan['files'].items())
with (root/'checks.json').open('x')as fp:json.dump(snapshots,fp,sort_keys=True)
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=solves,updates=0,n=len(snapshots),baselines=sha(root/'baselines.npz'),checks=sha(root/'checks.json'),maps=sha(path))))
print('CPU_PREFLIGHT_PASS')
