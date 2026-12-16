"""V891. CPU independent audit and post-hoc paired binding. No evaluation labels."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==400 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()

def read(f):return json.loads(Path(f).read_bytes())
def run(i):return Path('runs/ed_v%d_dec16'%i)
d=run(890);p=read(d/'plan.json');result=read(d/'result.json')
assert sha(d/'result.json')=='bddd30f6129e15c2931f64c9c926eeff1960ff118f095199e4b0fab4e36af141'
assert sha(d/'plan.json')==result['plan_SHA']
for i in [889,890]:
    s=read(run(i)/'final_status.json');t=read(run(i)/'root_terminal_native.json')
    assert s['status']=='COMPLETE'and s['exit']['all_owned_processes_gone']and len(t['seen'])==4 and t['ownerExit']==0 and not t['remaining']
    for k,v in read(run(i)/'result.json')['exports'].items():guard();assert sha(run(i)/k)==v
for k,v in p['files'].items():guard();assert sha(k)==v
order=read(p['order'])
snapshots={}
for j,arm in enumerate(p['variants']):
    last=None
    for step in [126,252]:
        guard()
        name=arm+'_'+str(step)
        f=d/(name+'.pt')
        state=torch.load(f,map_location='cpu',weights_only=True)
        assert state['step']==state['cursor']==step==len(state['history'])
        assert state['completed']==252*j+step==state['calls']['train']//3
        assert state['calls']['infer']==265*j
        assert state['epoch']*42==step and state['rows']==2870*state['epoch']
        assert state['phase']=='after_update' and state['phase_step']==0
        assert state['answers']==7559*state['epoch'] and state['plan']==result['plan_SHA'] and state['order']==order
        assert sum(u[-1]for u in state['history'])==768*state['epoch']
        assert state['scaler'] is None and state['dtype']=='fp32' and state['accum']==0
        assert state['arm']==arm and state['base']==p['control']
        assert state['features']==[p['files'][p[k]]for k in ('features','second','train','attributes','readout')]
        assert state['cpu'].numel()>0 and state['gpu'].numel()>0 and len(state['numpy'])==5 and len(state['python'])==3
        assert all(all(math.isfinite(x)for x in r) and r[2]>0 for r in state['history'])
        if last is not None:assert last==state['history'][:126]
        last=state['history']
        model=state['model'];opt=state['optimizer']
        assert len(opt['param_groups'])==2 and len(opt['state'])==len(model)
        assert sorted(sum(state['ownership'],[]))==sorted(model)
        for names,grp in zip(state['ownership'],opt['param_groups'],strict=True):
            for n0,k in zip(names,grp['params'],strict=True):
                rec=opt['state'][k]
                assert int(rec['step'])==step and model[n0].shape==rec['exp_avg'].shape==rec['exp_avg_sq'].shape
                assert all(t.isfinite().all()for t in [model[n0],rec['exp_avg'],rec['exp_avg_sq']])
        snapshots[name]=dict(steps=step,rows=state['rows'],answers=state['answers'],full=sha(f),peak_gradient=max(r[2] for r in last))
    z=dict(np.load(d/(arm+'_252.npz')))
    assert all(np.isfinite(t).all() for t in z.values())
    ix=torch.tensor(z['ix'],dtype=torch.long);wt=torch.from_numpy(z['weights'])
    assert ix.shape==wt.shape==(3413,8) and torch.allclose(wt.sum(1),torch.ones(len(ix)),atol=2e-6)
    kp=F.normalize((F.normalize(model['V'])[ix]*wt[:,:,None]).sum(1))
    diff=float((kp-torch.from_numpy(z['kp'])).abs().max())
    assert diff<1e-5
    assert np.max(abs(z['main']-z['lex']-z['context']))<1e-5
    mu=z['task_first']*z['task_selector'][:,:1]+z['task_second']*z['task_selector'][:,1:]
    assert np.allclose(mu,z['task_meaning'],atol=1e-6)
    assert np.array_equal(np.flatnonzero(z['task_role'].argmax(1)==5),z['active'])
    snapshots[name]['kp_gap']=diff
    if arm=='factor':speak=F.normalize(model['speak'].double()).numpy();a=z
    del model,state,opt,z
guard()
def fix(role,attr,order='first',tau=2.):
    # Only model scores enter. No text, labels, source indices or supplied boundaries.
    def log_softmax(z,axis=-1):return z-np.logaddexp.reduce(z,axis=axis,keepdims=True)
    def softmax(z,axis=-1):return np.exp(log_softmax(z,axis))
    lp=log_softmax(role.astype(float),axis=-1)
    prop=softmax(attr.astype(float),axis=-1)
    active=np.flatnonzero((role[:,5]-role[:,:5].max(1))>tau)
    n=len(lp);prior=-1;edits=[]
    for j in active:
        # A new decision ends the preceding episode. Pair both attributes locally.
        pairs=[]
        for a in range(prior+1,j):
            for b in range(a+1,min(a+7,j)):
                score=lp[a,1]+lp[b,2]+np.log(max(1e-12,1-prop[a]@prop[b]))
                if score> -2:pairs.append((a,b,score))
        if pairs:
            a,b,_=max(pairs,key=lambda p:p[2]+(1 if order=='last'else -1)*np.log(1+p[0]-prior))
            right=min((k for k in active if k>j),default=n)
            rr=np.arange(b+1,right)
            if not len(rr):prior=j;continue
            ll=np.logaddexp(lp[rr,3],lp[rr,4])
            k=int(rr[(ll-.25*np.log1p(abs(rr-j))).argmax()])
            if max(lp[k,3:5])> -1 and k!=j:
                sel=softmax(lp[k,3:5])
                mu=sel@prop[[a,b]]
                edits.append([int(j),a,b,k,float(mu[0]),float(mu[1])])
        prior=j
    return edits

# Compute vocabulary scores in a two-dimensional basis once. No candidate restriction.
table=torch.load(p['readout'],map_location='cpu',mmap=True,weights_only=True)['table'][0]
bibliography=table.float().double().numpy()
assert bibliography.shape==(199998,128)
basis=speak@bibliography.T
calls=1
def words(mu):
    global calls
    words=[]
    for i in range(0,len(mu),64):
        guard();calls+=1
        assert calls<=400
        words.append((mu[i:i+64]@basis).argmax(1))
    return np.concatenate(words)
F0=np.load(p['second']);base=F0['emitted'];off=F0['offsets']
active=a['active']
donor=np.arange(len(base))
for i in range(0,len(off)-1,2):
    l,m,r=off[i:i+3]
    if m-l==r-m:donor[l:m]+=r-m;donor[m:r]-=r-m
mu=a['task_meaning'][active]
for name,q in [('normal',mu),('neutral',mu*0+.5),('inverted',mu[:,::-1]),('paired',a['task_meaning'][donor[active]])]:
    test=base.copy();test[active]=words(q)
    assert np.array_equal(test,a['out_'+name]),name
records={}
for mode in ('first','last'):
    edits=[]
    for i,(l,r)in enumerate(zip(off,off[1:])):
        if i%32==0:guard()
        for j,u,v,k,w1,w2 in fix(a['task_role'][l:r],a['task_attr'][l:r],mode):
            edits.append((l+j,i,j,u,v,k,w1,w2))
    loc=np.array([t[0]for t in edits])
    values=np.array([t[-2:]for t in edits])
    assert len(loc)<=3000
    records[mode+'_trace']=np.array(edits)
    for key,inputs in [('normal',values),('inverted',values[:,::-1])]:
        out=base.copy();out[loc]=words(inputs)
        records[mode+'_'+key]=out
    guard()
records['basis']=basis
assert not torch.cuda.is_initialized() and all(sha(f)==v for f,v in plan['files'].items())
with (root/'decoded.npz').open('xb')as f:np.savez(f,**records)
with (root/'checks.json').open('x')as f:json.dump(snapshots,f,sort_keys=True)
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=0,updates=0,n=len(snapshots),decoded=sha(root/'decoded.npz'),checks=sha(root/'checks.json'))))
print('CPU_PREFLIGHT_PASS')
