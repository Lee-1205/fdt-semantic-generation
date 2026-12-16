"""V884. Audit all saved checkpoints and construct count baselines. No evaluation labels."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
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
inputs=read(a(881)/'inputs.json')
training=read(a(881)/'supervision.json')
pos=np.cumsum([0]+list(map(len,inputs)))
X=torch.tensor(np.concatenate(inputs))
take=torch.tensor([pos[i]+j for i,j,k,l,d in training])
y=torch.tensor([k for _,_,k,l,d in training])
assert len(set(take.tolist()))==7559 and int(take.max())<36838
stop=int(pos[-1]);out={}
words=np.array(X[:stop].tolist())
s=np.repeat(np.arange(len(inputs)),np.diff(pos))
ii=np.arange(stop)
base=np.bincount(y.numpy(),minlength=40).astype(float)
prior=base/base.sum()
out['majority']=np.broadcast_to(prior,(stop-36838,40)).copy()
def neighborhood(k):
    j=np.clip(ii+k,0,len(ii)-1)
    return np.where((s[ii]==s[j])&(j==ii+k),words[j],-1)
def conditional(k):
    v=neighborhood(k)
    count=defaultdict(lambda:np.zeros(40))
    for t,l in zip(v[take.numpy()],y.tolist()):count[int(t)][l]+=1
    hits=np.stack([count[int(t)]for t in v[36838:]])
    return hits.sum(1,keepdims=True),(hits+3*prior)/(hits.sum(1,keepdims=True)+3)
c,unigram=conditional(0)
nb=sum(conditional(k)[1]/abs(k) for k in (-1,1,-2,2,-3,3))/(2*(1+.5+1/3))
out.update(local_counts=nb,lexical_counts=unigram,backoff=(unigram*c+3*nb)/(c+3))
assert all(v.shape==(stop-36838,40)and np.isfinite(v).all()for v in out.values())
guard()
with (root/'baselines.npz').open('xb')as fp:np.savez(fp,**out)
assert all(np.array_equal(out[k],np.load(root/'baselines.npz')[k])for k in out)
order=read(a(881)/'order.json')
assert len(order)==252 and all(sorted(sum(order[j:j+42],[]))==list(range(2006))for j in range(0,252,42))
ex=Counter(i for i,j,k,l,d in training)
snapshots={}
for v in [883]:
    d=run(v);p=read(d/'plan.json');report=read(d/'result.json')
    assert sha(d/'plan.json')==report['plan_SHA'] and report['updates']==1008 and report['base_updates']==0
    assert report['calls']==dict(train=1008,infer=336,probe=0,control=0) and report['rows']==48144
    assert all(sha(k)==h for k,h in p['files'].items())
    for j,arm in enumerate(p['variants']):
        last=None
        for step in [84,168,252]:
            guard()
            name=arm+'_'+str(step)
            f=d/(name+'.pt')
            assert sha(f)==report['exports'][f.name]
            state=torch.load(f,map_location='cpu',weights_only=True)
            assert state['step']==state['cursor']==step==len(state['history'])
            assert state['completed']==252*j+step==state['calls']['train']
            assert state['calls']['infer']==84*j+28*(step//84-1)
            assert state['epoch']*42==step and state['rows']==2006*state['epoch']
            assert state['phase']=='after_update' and state['phase_step']==0
            assert state['answers']==7559*state['epoch'] and state['plan']==report['plan_SHA'] and state['order']==order
            assert state['scaler'] is None and state['dtype']=='fp32' and state['accum']==0
            assert state['arm']==arm and state['base']==p['control'] and state['features']==p['files'][p['features']]
            assert state['cpu'].numel()>0 and state['gpu'].numel()>0 and len(state['numpy'])==5 and len(state['python'])==3
            assert all(int(r[3])==sum(ex[i] for i in order[b])and all(math.isfinite(x)for x in r) and r[2]>0 for b,r in enumerate(state['history']))
            if last is not None:assert last==state['history'][:step-84]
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
            assert all(len(t)==3413 and np.isfinite(t).all() for t in u.values())
            ix=torch.tensor(u['ix'],dtype=torch.long);wt=torch.from_numpy(u['wt'])
            assert ix.shape==wt.shape==(3413,8) and torch.allclose(wt.sum(1),torch.ones(len(ix)),atol=2e-6)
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
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,n=len(snapshots),baselines=sha(root/'baselines.npz'),checks=sha(root/'checks.json'))))
print('CPU_PREFLIGHT_PASS')
