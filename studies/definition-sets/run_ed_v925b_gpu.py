"""V925B. Conditional metric from frozen neural and emergent sets. One bounded, paired experiment."""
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

from owned_output_size_v52 import owned_output_bytes
import learning_io_v2 as io

class Budget:
    def __init__(self,p,pre):
        self.pre=pre
        self.out=Path(p['output'])
        self.stop=(P/'research/artifacts/ed_v925b_dec17/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 2800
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
            if owned_output_bytes(self.out)>460*2**20:raise OSError('artifact cap')
            io.atomic_json(self.out/'progress.json',dict(memory=watch.stats,rows=i,calls=self.calls,updates=getattr(self,'step',0),phase=getattr(self,'phase','initial'),time=time.time(),pid=os.getpid()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--preflight',action='store_true')
    a=ap.parse_args();p=io.load_json(a.plan);out=a.output.resolve();pre=a.preflight
    if not __debug__:raise ValueError('asserts required')
    assert p['schema']=='ed_v925b_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v925b_dec17'
    assert p['authorized']==(not pre) and p['max_attempts']==1536 and p['train_rows']==34437 and p['solve_cap']==0
    assert p['max_calls']==2800 and p['upper_calls']==2800 and p['wall_seconds']==900 and p['rows']==177907
    assert p['max_output_bytes']==480*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V925B_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==1175760 and p['epochs']==6 and p['seed']==925
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(925);random.seed(925);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[128,768]
    for f,h in p['files'].items():assert sha(f)==h,f
    assert p['exact']==p['gold_condition']==False and p['token_cap']==768
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.18)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)

    from model_ed_v925 import Sense,contrast
    assert p['variants']==['continuous','sets']and p['contract']=='fine_contrast' and p['batch']==256
    assert not any(Path(k).name in ('gold.json','scoring.json','inputs.json','keys.json','train_audit.json','contrasts.npz') for k in p['files'])
    np.random.seed(925)
    def readpack(file,size):
        with np.load(file,allow_pickle=False)as z:
            assert set(z.files)=={'feat','leaf','topic','mass'}
            u=tuple(torch.from_numpy(z[k])for k in ('feat','topic','leaf','mass'))
        assert [tuple(x.shape)for x in u]==[(size,j)for j in (224,605,32,32)]
        assert all(x.isfinite().all() for x in u)and 0<=int(u[2].min())<=int(u[2].max())<1567
        assert torch.allclose(u[3].sum(1),torch.ones(size),atol=1e-5)
        return u
    train=readpack(p['features'],34437)
    held=readpack(p['held'],177907)
    with np.load(p['order'])as z:order=torch.from_numpy(z['triples']).long()
    assert tuple(order.shape)==(6,32660,3)and order.min()==0 and order.max()==34436
    for a0 in order:
        assert a0[:,0].unique().numel()==32660 and (a0[:,0]!=a0[:,1]).all()and (a0[:,1]!=a0[:,2]).all()
    before=state_sha([train,held,order])
    data=tuple(v.to(dev)for v in train)
    assert before==state_sha([data,held,order])
    def make(arm):
        torch.manual_seed(925)
        model=Sense(arm).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01,foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in model.parameters()}
        return model,opt
    def batch(b):
        ep,j=divmod(b,128)
        return order[ep,j*256:(j+1)*256].flatten().to(dev)
    def step(model,opt,b):
        model.train()
        for g in opt.param_groups:g['lr']=.0015*(.2+.8*math.cos(b/768*math.pi/2)**2)
        rows=batch(b)
        m.charge('probe'if pre else 'train')
        v=model(*(q[rows]for q in data))
        loss,d=contrast(v)
        assert loss.isfinite() and 0<loss.item()<11
        loss.backward()
        if b==0:
            assert all(float(t.grad.norm())>0 for t in [model.local.weight,model.topic.weight,model.address.weight])
            assert (float(model.members.grad.norm())>0)==(model.arm=='sets')
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        return [float(loss.detach()),float(d.mean().detach()),float(norm),int((d>0).sum()),int(d.numel()),len(rows)]
    def snapshot(model,opt,h):
        rng=np.random.get_state()
        return dict(plan=sha(a.plan),base=p['control'],features=[p['files'][p[k]]for k in ('features','order','held')],arm=model.arm,
            step=len(h),cursor=len(h),epoch=len(h)//128,order=order,rows=sum(t[5]for t in h),triples=sum(t[4]for t in h),
            model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=h,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step,ownership=[[next(n for n,x in model.named_parameters()if x is t)for t in g['params']]for g in opt.param_groups],
            phase_step=len(h)%128,decay='cosine768',dtype='fp32',frozen=before)
    def restore(s):
        assert s['triples']==sum(t[4]for t in s['history']) and s['phase_step']==len(s['history'])%128
        assert s['plan']==sha(a.plan) and torch.equal(s['order'],order)and s['cursor']==len(s['history']) and s['frozen']==before
        model,opt=make(s['arm'])
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['cpu'])
        if not pre:torch.cuda.set_rng_state(s['gpu'])
        random.setstate(s['python'])
        name,z,*more=s['numpy'];np.random.set_state((name,np.array(z,dtype=np.uint32),*more))
        return model,opt
    m.step=0
    if pre:
        assert len(batch(127))==3*(order.size(1)%256)==444 and len(batch(128))==768
        assert all(torch.equal(torch.cat([batch(e*128+j)for j in range(128)]),order[e].flatten()) for e in range(6))
        for arm in p['variants']:
            model,opt=make(arm)
            row=step(model,opt,0)
            buf=BytesIO();torch.save(snapshot(model,opt,[row]),buf);buf.seek(0)
            want=step(model,opt,1)
            other,oo=restore(torch.load(buf,weights_only=True))
            got=step(other,oo,1)
            assert want==got and state_sha(model.state_dict())==state_sha(other.state_dict()) and state_sha(opt.state_dict())==state_sha(oo.state_dict())
            with torch.no_grad():
                model.eval()
                for mode in ('normal','no_sets'):
                    m.charge('probe');v=model(*(x[:256]for x in held),mode=mode)
                    m.charge('probe');q=model(*(x[:256].flip(0)for x in held),mode=mode)
                    assert (v-q.flip(0)).abs().max()<1.e-5 and v.shape==(256,64)and torch.isfinite(q).all()
        assert before==state_sha([data,held,order])and m.calls['probe']==14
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
    def evaluate(model,b):
        model.eval()
        modes=['normal']
        if b==768 and model.arm=='sets':modes+=['no_sets','rotate','no_topic']
        for mode in modes:
            values=[]
            for j in range(0,177907,1024):
                m.charge('infer')
                z=model(*(q[j:j+1024].to(dev)for q in held),mode=mode)
                assert torch.isfinite(z).all()
                values.append(z.cpu().numpy())
            f=out/(model.arm+'_'+str(b)+'_'+mode+'.npy')
            with f.open('xb')as fd:np.save(fd,np.concatenate(values))
            report['exports'][f.name]=sha(f)
    seeds=[]
    for arm in p['variants']:
        m.phase='training';m.progress(m.rows)
        model,opt=make(arm)
        seeds.append(state_sha(model.state_dict()))
        history=[]
        for b in range(768):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=history[-1][5]
            if b+1 in p['keep']:
                model,opt=save(model,opt,history)
                m.phase='readout';m.progress(m.rows)
                evaluate(model,b+1)
                m.phase='training';m.progress(m.rows)
        assert sum(x[4]for x in history)==195960
        report['arms'][arm]=dict(updates=len(history),allocated=sum(t.numel()for t in model.parameters()),
            mean_losses=[np.mean(history[i:i+128],axis=0).tolist()for i in range(0,768,128)])
    assert seeds[0]==seeds[1]
    report['initial']=seeds
    assert m.step==1536 and m.rows==1175760 and m.calls['train']==1536 and m.calls['infer']==1218
    assert state_sha([data,held,order])==before
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats,frozen=before)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v925b_dec17/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v925b_dec17')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
