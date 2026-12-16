"""Standalone word-meaning pilot on frozen V799 states. No text retrieval or decoder."""
import os,sys,json,time,random,hashlib,shutil,math,argparse
from pathlib import Path
from ed_memory_v576 import Watch,LIMITS
w=Watch();w.check(True)
P=Path(__file__).resolve().parents[1]
import learning_io_v2 as io
ap=argparse.ArgumentParser()
ap.add_argument('--plan',required=True,type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--preflight',action='store_true')
a=ap.parse_args();pre=a.preflight
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
p=io.load_json(a.plan);out=a.output.resolve()
assert __debug__ and p['schema']=='ed_v813_raw' and p['device']=='cpu' and p['authorized']==(not pre)
assert out==Path(p['output'])==P/'runs/ed_v813_dec16' and p['memory']==LIMITS and p['seed']==801
assert (p['train_rows'],p['batch'],p['epochs'],p['max_attempts'],p['total_exposure'],p['max_calls'])==(21370,256,4,1344,427936,1440)
assert p['variants']==['paired','shuffled','locked','direct'] and p['lr']==[.001,.001] and p['exact']==False
if not pre:
    assert sha(a.plan)==os.environ['FDT_ED_V813_PLAN']and (out/'owner_started.json').exists()and p['deadline']-p['start']==900 and p['cutoff']==p['start']+780
    with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),plan=sha(a.plan)),f)
for k,v in p['files'].items():assert sha(k)==v,k
import torch, numpy as np
from torch.nn import functional as F
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
torch.manual_seed(801);random.seed(801);np.random.seed(801)
from owned_output_size_v52 import owned_output_bytes
stop=a.plan.parent/'cpu_preflight_owned/STOP'if pre else out/'STOP'
end=time.time()+65 if pre else p['cutoff']
calls=updates=exposure=0
def guard(phase,log=False):
    w.check()
    assert calls<=(180 if pre else 1440) and updates<=1344 and exposure<=427936
    if time.time()>=end or stop.exists() or shutil.disk_usage(P).free<105*2**30:raise InterruptedError('STOP')
    if log and not pre:
        assert owned_output_bytes(out)<275*2**20
        io.atomic_json(out/'progress.json',dict(phase=phase,calls=calls,updates=updates,rows=exposure,time=time.time(),memory=w.stats))
guard('load',True)
# Read training rows only. No access to dev labels by this process.
with np.load(p['source'],allow_pickle=False)as archive:
    h=torch.from_numpy(archive['h'].astype('float32'))
    ids=archive['ids'].astype('int64')
assert h.shape==(25060,1536)
tr=io.load_json(p['labels'])
assert len(tr)==21370 and [r[0] for r in tr]==ids[:21370].tolist()and all(r[3]=='train'for r in tr)
Y=torch.tensor([r[1]for r in tr]);lem=torch.tensor([r[2]for r in tr])
assert (Y.min(),Y.max())==(0,9)
perm=torch.randperm(len(Y),generator=torch.Generator().manual_seed(801))
order=[torch.randperm(len(Y),generator=torch.Generator().manual_seed(802+i)).split(256)for i in range(4)]
assert all(torch.equal(torch.cat(e).sort().values,torch.arange(len(Y)))and len(e)==84 and len(e[-1])==122 for e in order)
batches=sum([list(g) for g in order],[])
base=torch.load(p['basefile'],map_location='cpu',weights_only=True,mmap=True)
def unit(x):return F.normalize(x,dim=-1)
# Standardization learned only from training rows. Frozen prior values.
# TRAIN-only pairs with identical token and coarse POS, differing type.
from collections import defaultdict
pool=defaultdict(lambda:defaultdict(list))
for i,(t,y,l,_,pos) in enumerate(tr):pool[t,pos][y].append(i)
groups=[g for g in pool.values()if len(g)>1]
assert len(groups)==886
rng=random.Random(813)
def pair():
    g=rng.choice(groups);a,b=rng.sample(list(g),2)
    return (rng.choice(g[a]),rng.choice(g[b]))
pairs=torch.tensor([[pair()for _ in range(32)]for _ in batches])
assert (Y[pairs[:,:,0]]!=Y[pairs[:,:,1]]).all()
noise=torch.randint(0,2,(336,32),generator=torch.Generator().manual_seed(813))
center=h[:21370].mean(0);std=h[:21370].std(0).clamp_min(.01)
V=base['prior'][0]
assert V.shape==(1024,128)
class Sem(torch.nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.C=torch.nn.Parameter(torch.randn(10,128,generator=torch.Generator().manual_seed(804)))
        self.register_buffer('center',center.clone());self.register_buffer('std',std.clone())
        self.W=torch.nn.Parameter(base['bind.weight'][0][:128].clone())
        self.b=torch.nn.Parameter(base['bind.bias'][0][:128].clone())
        self.K=torch.nn.Parameter(base['anchors'][0].clone(),requires_grad=arm in ('paired','shuffled'))
    def forward(self,x):
        global calls
        calls+=1;guard(self.arm)
        q=unit(F.linear((x-self.center)/self.std,self.W,self.b))
        logits=q@unit(self.K).T
        vals,ind=logits.topk(8,dim=-1)
        mu=torch.zeros_like(logits).scatter_(1,ind,(18*vals).softmax(-1))
        return q,mu,(logits*18).softmax(-1)
def make(arm):
    net=Sem(arm)
    g=[dict(params=[net.W,net.b,net.C],lr=.001)]
    if net.K.requires_grad:g.append(dict(params=[net.K],lr=.001))
    opt=torch.optim.AdamW(g,weight_decay=.01,foreach=False)
    assert {id(t)for t in net.parameters()if t.requires_grad}=={id(t)for g in opt.param_groups for t in g['params']}
    return net,opt
def pred(net,z):
    return 12*(unit(z)@unit(net.C).T)
def objective(net,q,mu,s,y):
    if net.arm=='direct':return F.cross_entropy(pred(net,q),y)
    raw=F.cross_entropy(pred(net,s@V),y)
    hard=F.cross_entropy(pred(net,mu@V),y)
    # Hutchinson-free occupancy penalty on the dense path, minimum at uniform average.
    return .5*(raw+hard)+.01*(1024*s.mean(0).square().sum()-1)
def step(net,opt,j):
    global exposure,updates
    sl=batches[j]
    y=Y[sl]
    assert sl.max()<21370
    opt.zero_grad(set_to_none=True)
    ix=pairs[j]
    q,m,s=net(h[torch.cat((sl,ix.flatten()))])
    n=len(sl)
    value=objective(net,q[:n],m[:n],s[:n],y)
    labels=Y[ix]
    if net.arm=='shuffled':labels=torch.where(noise[j,:,None].bool(),labels.flip(1),labels)
    def contrast(z):
        logits=pred(net,z[n:]).view(32,2,10)
        raw=logits.gather(2,labels[:,None,:].expand(-1,2,-1))
        delta=raw[:,:,0]-raw[:,:,1]
        # Both directions correct, plus correct absolute label among all ten.
        return F.softplus(delta[:,1]-delta[:,0]).mean()+.5*F.cross_entropy(logits.reshape(-1,10),labels.flatten())
    value+=.75*(contrast(q) if net.arm=='direct'else .5*(contrast(s@V)+contrast(m@V)))
    assert torch.isfinite(value)
    value.backward()
    assert all(t.requires_grad==(t.grad is not None)for t in net.parameters())
    gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    assert gn>0
    opt.step();opt.zero_grad(set_to_none=True)
    updates+=1;exposure+=len(sl)+64
    return [float(value.detach()),float(gn)]
def snap(net,opt,j,history):
    return dict(arm=net.arm,model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
        python=random.getstate(),numpy=[np.random.get_state()[0],np.random.get_state()[1].tolist(),*np.random.get_state()[2:]],
        scaler=None,epoch=j//84,cursor=j,pairs=pairs,noise=noise,batches=batches,permutation=perm,phase='boundary',gradient=None,
        exposure=exposure,attempts=updates,updates=updates,plan=sha(a.plan),calls=calls,history=history)
def equal(x,y):
    if isinstance(x,torch.Tensor):return torch.equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k])for k in x)
    if isinstance(x,(list,tuple)):return len(x)==len(y)and all(equal(v,w)for v,w in zip(x,y))
    return x==y
def restore(s):
    net,opt=make(s['arm']);net.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
    torch.set_rng_state(s['rng']);random.setstate(s['python'])
    typ,xx,*rest=s['numpy'];np.random.set_state((typ,np.asarray(xx,dtype='uint32'),*rest))
    assert equal(s['pairs'],pairs)and equal(s['noise'],noise)and equal(s['batches'],batches)and equal(s['permutation'],perm)and s['plan']==sha(a.plan)
    return net,opt
if pre:
    import io as data
    for arm in p['variants']:
        n,o=make(arm);h0=step(n,o,0)
        buf=data.BytesIO();torch.save(snap(n,o,1,[h0]),buf);buf.seek(0)
        other,oo=restore(torch.load(buf,weights_only=True))
        assert step(n,o,1)==step(other,oo,1) and equal(n.state_dict(),other.state_dict()) and equal(o.state_dict(),oo.state_dict())
        assert all(torch.equal(x,y)for x,y in zip(n(h[:10]),other(h[:10])))
    result=dict(read_only=True,temporary_probe_steps=updates,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),plan_SHA=sha(a.plan))
    print('CPU_PREFLIGHT_REPORT '+json.dumps(result));print('CPU_PREFLIGHT_PASS')
    raise SystemExit
report=dict(plan_SHA=sha(a.plan),exports={},arms={},base_updates=0)
for arm in p['variants']:
    net,opt=make(arm);history=[]
    for j in range(336):
        if j%12==0:guard(arm,True)
        history.append(step(net,opt,j))
        if (j+1)%84==0:
            path=out/(arm+'_%03d.pt'%(j+1))
            payload=snap(net,opt,j+1,history)
            with path.open('xb')as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
            test=torch.load(path,weights_only=True)
            assert equal(test,payload)
            net,opt=restore(test);report['exports'][path.name]=sha(path)
            io.atomic_json(out/'latest.json',dict(updates=updates,state=path.name,sha=sha(path)))
    assert torch.isfinite(net.W).all()and torch.isfinite(net.K).all()
    assert (arm in ('direct','locked'))==torch.equal(net.K,base['anchors'][0])
    saved=[]
    with torch.no_grad():
        for block in h.split(2048):
            q,m,_=net(block)
            vals,ix=m.topk(8,1);assert torch.isfinite(q).all() and torch.allclose(vals.sum(1),torch.ones(len(vals)),atol=1e-6)
            saved.append((q,ix,vals,pred(net,q if arm=='direct' else m@V)))
    path=out/(arm+'.npz')
    query,ix,mass,logits=[torch.cat(x).numpy()for x in zip(*saved)]
    with path.open('xb')as f:np.savez(f,query=query,ix=ix.astype('uint16'),mass=mass,logits=logits)
    report['exports'][path.name]=sha(path)
    report['arms'][arm]=dict(history=history,updates=336)
    guard(arm,True)
assert calls==1396 and updates==1344 and exposure==427936
assert all(sha(k)==v for k,v in p['files'].items())
guard('terminal',True)
report.update(calls=calls,updates=updates,exposure=exposure,seconds=time.time()-p['start'],memory=w.stats)
io.atomic_json(out/'result.json',report)
