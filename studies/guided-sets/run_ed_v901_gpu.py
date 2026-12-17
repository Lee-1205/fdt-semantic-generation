"""V901. Fit fuzzy memberships from semantic annotations with matched seed-free control."""
from pathlib import Path
import sys,time,json,os,shutil,argparse,hashlib
P=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(P),str(P/'src'),str(P/'scripts')]
from ed_memory_v576 import Watch,MemoryStop,LIMITS

watch=Watch()
watch.check(True)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['ONEDNN_PRIMITIVE_CACHE_CAPACITY']='16'
os.environ['DNNL_PRIMITIVE_CACHE_CAPACITY']='16'
import torch,math
watch.check()
from torch.nn import functional as F

from io import BytesIO
import numpy as np
import copy,random
from shard_ed_v747 import state_sha,sha
from compact_ed_v747 import trimmed,verify_recompute,Update
from owned_output_size_v52 import owned_output_bytes
import learning_io_v2 as io

class Budget:
    def __init__(self,p,pre):
        self.pre=pre
        self.out=Path(p['output'])
        self.stop=(P/'research/artifacts/ed_v901_dec17/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 5300
        self.cut=time.time()+78 if pre else p['cutoff']
        self.charges=0
        self.calls=dict(train=0,infer=0,probe=0,control=0)
    def check(self,*args):
        watch.check()
        if time.time()>=self.cut or ((self.stop.exists() or (self.out/'STOP').exists()) and (self.pre or (getattr(self,'phase','')!='training' and not getattr(self,'saving',False)))):raise InterruptedError('cutoff or STOP')
    def charge(self,key):
        self.check()
        if sum(self.calls.values())>=self.limit:raise RuntimeError('cap')
        self.calls[key]+=1
        self.charges+=1
        if self.charges%16==0:self.progress(self.rows)
    def progress(self,i):
        self.rows=i
        self.check()
        if shutil.disk_usage(P).free<102*2**30:raise OSError('floor')
        if not self.pre:
            if torch.cuda.is_initialized():watch.stats.update(gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),gpu_peak=torch.cuda.max_memory_reserved())
            if owned_output_bytes(self.out)>340*2**20:raise OSError('artifact cap')
            io.atomic_json(self.out/'progress.json',dict(memory=watch.stats,rows=i,calls=self.calls,updates=getattr(self,'step',0),phase=getattr(self,'phase','initial'),time=time.time(),pid=os.getpid()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--preflight',action='store_true')
    a=ap.parse_args();p=io.load_json(a.plan);out=a.output.resolve();pre=a.preflight
    if not __debug__:raise ValueError('asserts required')
    assert p['schema']=='ed_v901_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v901_dec17'
    assert p['authorized']==(not pre) and p['max_attempts']==4616 and p['train_rows']==30894 and p['solve_cap']==0
    assert p['max_calls']==5300 and p['upper_calls']==5300 and p['wall_seconds']==900 and p['rows']==38838
    assert p['max_output_bytes']==360*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V901_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==295296 and p['epochs']==4 and p['seed']==901
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(901);random.seed(901);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[2308]
    for f,h in p['files'].items():assert sha(f)==h,f
    from model_ed_v780 import Codec as Base,pieces
    from model_ed_v784 import Codec
    import gc
    from shard_ed_v747 import chunks
    assert p['exact']==p['gold_condition']==False and p['token_cap']==6400
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.18)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    from model_ed_v901 import Sets,compile_prior,memberships
    assert p['variants']==['seed','plain']and p['contract']=='fuzzy_sets' and p['batch']==64
    assert not any(Path(k).name in ('gold.json','scoring.json','inputs.json','keys.json') for k in p['files'])
    np.random.seed(901)
    with np.load(p['features'],allow_pickle=False)as z:
        assert set(z.files)=={'ids','offsets','labels','ix','weight','parent'}
        ids,off,y,ix,weight,parent=[torch.from_numpy(z[t]).long()if t!='weight'else torch.from_numpy(z[t])for t in ('ids','offsets','labels','ix','weight','parent')]
    n=30894
    assert ids.shape==(891797,)and len(y)==off[n]==713890 and int((y>=0).sum())==138019
    assert 0<=int(ids.min()) and int(ids.max())<len(weight) and int(y.min())==-1 and int(y.max())<40
    assert ix.shape==weight.shape==(151275,12)and ix.min()>=0 and ix.max()<1024
    assert len(parent)==1024 and parent.min()==0 and parent.max()==39
    assert ((weight>=0)&weight.isfinite()).all()and ((weight.sum(1)-weight.sum(1).round()).abs()<1.e-5).all()
    address=torch.zeros(len(weight),dtype=torch.long)
    vocab=ids[:len(y)].unique(sorted=True)
    assert len(vocab)==33111 and int(vocab.min())>=2
    address[vocab]=torch.arange(1,len(vocab)+1)
    prior=compile_prior(ix,weight,parent)
    assert torch.allclose(prior.sum(1),weight.sum(1))
    bank=tuple(q.to(dev)for q in (address,prior,ix,weight,parent))
    before=state_sha([ids,off,y,bank])
    lens=off.diff()
    assert len(lens)==38838 and lens.min()>0 and lens.max()<=100
    order=io.load_json(p['order'])
    assert len(order)==2308 and sum(map(len,order))==147648
    for j in range(0,2308,577):
        a0=np.bincount(sum(order[j:j+577],[]))
        assert len(a0)==n and (a0[:28888]==1).all()and (a0[28888:]==4).all()
    assert set(map(len,order))=={48,64}
    def padded(rows):
        lengths=lens[rows];t=torch.arange(int(lengths.max()))
        assert len(t)*len(rows)<=6400
        mask=t[None,:]<lengths[:,None]
        pos=(off[rows,None]+t[None,:]).masked_fill(~mask,0)
        return ids[pos].masked_fill(~mask,0).to(dev),mask.to(dev),pos
    rates=[.003,.095,.028]
    def make(arm):
        torch.manual_seed(901)
        model=Sets(len(vocab),arm).to(dev)
        groups=[[t for k,t in model.named_parameters()if k not in ('res','style.weight')],[model.res],[model.style.weight]]
        opt=torch.optim.AdamW([dict(params=g,lr=lr,weight_decay=0. if g is groups[1] else .01)for g,lr in zip(groups,rates)],foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in model.parameters()}
        return model,opt
    def step(model,opt,b):
        model.train()
        for g,lr in zip(opt.param_groups,rates):g['lr']=lr*(.20+.80*math.cos(b/2308*math.pi/2)**2)
        rows=order[b]
        x,mask,pos=padded(rows)
        m.charge('probe'if pre else 'train')
        out,lex,*_=model(x,mask,bank)
        target=y[pos].to(dev).masked_fill(~mask,-1)
        ce=F.cross_entropy(out.flatten(0,1),target.flatten(),ignore_index=-1)
        prior_ce=F.cross_entropy(lex.flatten(0,1),target.flatten(),ignore_index=-1)
        loss=ce+.2*prior_ce
        assert loss.isfinite() and 0<loss.item()<35
        loss.backward()
        if b==0:assert all(float(t.grad.norm())>0 for t in [model.res,model.style.weight,model.shared[0].weight,model.values])
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        return [float(loss.detach()),float(ce.detach()),float(norm),int((target!=-1).sum()),float(prior_ce.detach()),len(rows)]
    def snapshot(model,opt,history):
        rng=np.random.get_state()
        return dict(plan=sha(a.plan),base=p['control'],features=[p['files'][p[k]]for k in ('features','order')],arm=model.arm,
            step=len(history),cursor=len(history),epoch=len(history)//577,order=order,
            answers=sum(t[3]for t in history),rows=sum(t[5]for t in history),permutation=None,
            model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=history,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step,ownership=[ [next(n for n,x in model.named_parameters() if x is t)for t in g['params']]for g in opt.param_groups],phase_step=len(history)%577,decay='cosine2308',dtype='fp32')
    def restore(s):
        assert s['answers']==sum(t[3]for t in s['history']) and s['phase_step']==len(s['history'])%577
        assert s['plan']==sha(a.plan) and s['order']==order and s['permutation'] is None and s['cursor']==len(s['history'])
        model,opt=make(s['arm'])
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['cpu'])
        if not pre:torch.cuda.set_rng_state(s['gpu'])
        random.setstate(s['python'])
        name,z,*more=s['numpy'];np.random.set_state((name,np.array(z,dtype=np.uint32),*more))
        return model,opt
    m.step=0
    if pre:
        for arm in p['variants']:
            model,opt=make(arm)
            row=step(model,opt,0)
            buf=BytesIO();torch.save(snapshot(model,opt,[row]),buf);buf.seek(0)
            want=step(model,opt,1)
            other,oo=restore(torch.load(buf,weights_only=True))
            got=step(other,oo,1)
            assert want==got and state_sha(model.state_dict())==state_sha(other.state_dict()) and state_sha(opt.state_dict())==state_sha(oo.state_dict())
            with torch.no_grad():
                x,mask,_=padded([n,n+1])
                m.charge('probe');r=model(x,mask,bank)
                x[1]=0;m.charge('probe');q=model(x,mask,bank)
                assert all(torch.equal(u[0],v[0])for u,v in zip(r,q))
                x,mask,_=padded([int(lens.argmax())])
                for mode in ('normal','off'):
                    m.charge('probe');r=model(x,mask,bank,mode)
                    broad,fine=memberships(r)
                    assert broad.shape==(1,100,40) and fine.shape==(1,100,12)
                    assert broad.min()>=-1.e-6 and torch.allclose(broad.sum(-1)+fine.sum(-1),torch.ones_like(broad[...,0]))
                    if mode=='off'or arm=='plain':assert fine.max()==0
        assert before==state_sha([ids,off,y,bank])and m.calls['probe']==14
        print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,temporary_steps=6,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized(),calls=m.calls)))
        print('CPU_PREFLIGHT_PASS')
        return
    report=dict(plan_SHA=sha(a.plan),calls=m.calls,exports={},arms={},base_updates=0)
    def save(model,opt,history,reason=''):
        m.progress(m.rows)
        rec=snapshot(model,opt,history)
        assert all(t.grad is None and torch.isfinite(t).all()for t in model.parameters())
        f=out/(model.arm+'_'+str(len(history))+reason+'.pt')
        with f.open('xb')as fd:torch.save(rec,fd);fd.flush();os.fsync(fd.fileno())
        check=torch.load(f,weights_only=True,map_location='cpu')
        assert state_sha(check)==state_sha(rec)
        hv=sha(f);report['exports'][f.name]=hv
        io.atomic_json(out/'latest.json',dict(updates=m.step,arm=model.arm,checkpoint=f.name,sha=hv))
        return restore(check)
    @torch.no_grad()
    def evaluate(model):
        model.eval()
        packed={}
        def store(k,v):
            assert torch.isfinite(v).all()
            packed.setdefault(k,[]).append(v.cpu().numpy())
        for j in range(n,len(lens),64):
            x,mask,_=padded(list(range(j,min(j+64,len(lens)))))
            for mode in (('normal','off','withheld')if model.arm=='seed'else ('normal',)):
                m.charge('infer')
                r=model(x,mask,bank,mode)
                store(mode,r[0][mask])
                if mode=='normal':
                    store('lexical',r[1][mask])
                    broad,fine=memberships(r)
                    assert broad.min()>=-1.e-6 and torch.allclose(broad.sum(-1)+fine.sum(-1),torch.ones_like(broad[...,0]))
                    if model.arm=='seed':store('fine',fine[mask])
        f=out/(model.arm+'.npz')
        with f.open('xb')as fd:np.savez(fd,**{k:np.concatenate(v)for k,v in packed.items()})
        report['exports'][f.name]=sha(f)
    seeds=[]
    for arm in p['variants']:
        m.phase='training';m.progress(m.rows)
        model,opt=make(arm)
        seeds.append(state_sha(model.state_dict()))
        history=[]
        for b in range(len(order)):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=len(order[b])
            if b+1 in p['keep']:
                model,opt=save(model,opt,history)
                m.phase='readout';m.progress(m.rows)
                evaluate(model)
                m.phase='training';m.progress(m.rows)
        assert sum(x[3]for x in history)==4*(130460+4*7559)
        report['arms'][arm]=dict(updates=len(history),trainable=sum(t.numel()for t in model.parameters()),
            mean_losses=[np.mean(history[i:i+577],axis=0).tolist()for i in range(0,2308,577)])
    assert seeds[0]==seeds[1]
    report['initial']=seeds
    assert m.step==4616 and m.rows==295296 and m.calls['train']==4616 and m.calls['infer']==500
    assert state_sha([ids,off,y,bank])==before
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats,frozen=before)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v901_dec17/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v901_dec17')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
