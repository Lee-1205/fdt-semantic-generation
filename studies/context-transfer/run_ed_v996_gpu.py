"""V996. One fixed unlabeled epoch. No evaluation data loaded."""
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
        self.stop=(P/'research/artifacts/ed_v996_dec17/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=5 if pre else 2489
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
    assert p['schema']=='ed_v996_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v996_dec17'
    assert p['authorized']==(not pre) and p['max_attempts']==2489 and p['train_rows']==10193431 and p['solve_cap']==0
    assert p['max_calls']==2489 and p['upper_calls']==2489 and p['wall_seconds']==900 and p['rows']==1788208
    assert p['max_output_bytes']==480*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==5
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V996_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==10193431 and p['epochs']==1 and p['seed']==996
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(996);random.seed(996);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[256,2489]
    for f,h in p['files'].items():assert sha(f)==h,f
    assert p['exact']==p['gold_condition']==False and p['token_cap']==10
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.18)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)


    from model_ed_v996 import Context,window
    np.random.seed(996)
    assert p['contract']=='neighbor_only' and p['batch']==4096
    with np.load(p['features'])as f:
        x,left,right,freq=[torch.from_numpy(f[k])for k in ('x','left','right','freq')]
    with np.load(p['order'])as f:order=torch.from_numpy(f['order'])
    assert len(x)==len(left)==len(right)==14613664 and len(freq)==20308 and len(order)==10193431
    assert int(x.max())==20307 and int(x.min())==0 and int(order.min())>=0 and int(order.max())<len(x)
    if pre:
        assert torch.equal(torch.bincount(x[order].long(),minlength=len(freq)),freq)
        assert np.all(np.diff(np.sort(order.numpy()))>0)
        assert ((left+right)<70).all() and (left==0).sum()==(right==0).sum()==1788208
    before=state_sha([x,left,right,freq,order])
    data=tuple(t.to(dev) for t in (x,left,right))
    def make():
        torch.manual_seed(996)
        net=Context()
        with torch.no_grad():
            prior=(freq[1:].float()+1).log()
            net.out.bias.copy_(prior-prior.mean())
        net=net.to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01,foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in net.parameters()}
        return net,opt
    def batch(b):
        assert 0<=b<2489
        at=order[b*4096:(b+1)*4096].long().to(dev)
        v=window(*data,at)
        y=data[0][at].long()-1
        assert int(y.min())>=0 and (v>0).any(1).all() and (v!=y[:,None]+1).all()
        return v,y
    def step(net,opt,b):
        net.train()
        for g in opt.param_groups:g['lr']=.006*(.2+.8*math.cos(b/2489*math.pi/2)**2)
        v,y=batch(b)
        if pre:v,y=v[:64],y[:64]
        m.charge('probe'if pre else 'train')
        logits=net(v)
        loss=F.cross_entropy(logits,y)
        assert loss.isfinite() and 0<loss.item()<25
        loss.backward()
        if b==0:assert all(float(t.grad.norm())>0 for t in net.parameters())
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        return [float(loss.detach()),float(norm),int((logits.argmax(1)==y).sum()),len(y)]
    def snapshot(model,opt,h):
        rng=np.random.get_state()
        return dict(plan=sha(a.plan),features=[p['files'][p[k]]for k in ('features','order')],step=len(h),cursor=len(h),epoch=len(h)//2489,order=order,
            rows=sum(t[3]for t in h),model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=h,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step,ownership=[[next(n for n,x in model.named_parameters()if x is t)for t in g['params']]for g in opt.param_groups],
            decay='cosine2489',dtype='fp32',frozen=before)
    def restore(s):
        assert s['plan']==sha(a.plan) and torch.equal(s['order'],order)and s['cursor']==len(s['history']) and s['frozen']==before
        model,opt=make()
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['cpu'])
        if not pre:torch.cuda.set_rng_state(s['gpu'])
        random.setstate(s['python'])
        name,z,*more=s['numpy'];np.random.set_state((name,np.array(z,dtype=np.uint32),*more))
        return model,opt
    m.step=0
    model,opt=make()
    if pre:
        assert len(batch(2488)[1])==2583 and len(batch(0)[1])==4096
        for j in [0,777,2488]:
            v,y=batch(j)
            for n in range(20):
                t=int(order[j*4096+n])
                expect=[int(x[t+i]) if -int(left[t])<=i<=int(right[t]) and x[t+i]!=x[t] else 0 for i in range(-5,6) if i]
                assert expect==v[n].tolist()
        row=step(model,opt,0);m.step+=1
        buf=BytesIO();torch.save(snapshot(model,opt,[row]),buf);buf.seek(0)
        want=step(model,opt,1)
        other,oo=restore(torch.load(buf,weights_only=True))
        got=step(other,oo,1)
        assert want==got and state_sha(model.state_dict())==state_sha(other.state_dict()) and state_sha(opt.state_dict())==state_sha(oo.state_dict())
        with torch.no_grad():
            u=batch(2488)[0][:64]
            m.charge('probe');v=model(u)
            m.charge('probe');q=model(u.flip(0))
            assert (v-q.flip(0)).abs().max()<1.e-5 and v.shape==(64,20307)and torch.isfinite(q).all()
        assert before==state_sha([x,left,right,freq,order])and m.calls['probe']==5
        print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,temporary_steps=3,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized(),calls=m.calls)))
        print('CPU_PREFLIGHT_PASS')
        return
    report=dict(plan_SHA=sha(a.plan),calls=m.calls,exports={},base_updates=0,initial=state_sha(model.state_dict()))
    def save(model,opt,history,reason=''):
        m.progress(m.rows)
        rec=snapshot(model,opt,history)
        assert all(t.grad is None and torch.isfinite(t).all()for t in model.parameters())
        f=out/('context'+'_'+str(len(history))+reason+'.pt')
        with f.open('xb')as fd:torch.save(rec,fd);fd.flush();os.fsync(fd.fileno())
        check=torch.load(f,weights_only=True,map_location='cpu')
        assert state_sha(check)==state_sha(rec)
        hv=sha(f);report['exports'][f.name]=hv
        io.atomic_json(out/'latest.json',dict(updates=m.step,arm='context',checkpoint=f.name,sha=hv))
        return restore(check)

    m.phase='training';m.progress(0)
    history=[]
    for b in range(2489):
        if (out/'STOP').exists():
            save(model,opt,history,'_stop')
            raise InterruptedError('stop after clean boundary')
        history.append(step(model,opt,b));m.step+=1;m.rows+=history[-1][3]
        if b+1 in p['keep']:
            model,opt=save(model,opt,history)
    assert m.rows==10193431 and m.step==m.calls['train']==2489
    assert before==state_sha([x,left,right,freq,order])
    report.update(allocated=sum(t.numel()for t in model.parameters()),loss_windows=[np.mean(history[i:i+128],axis=0).tolist()for i in range(0,2489,128)])
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats,frozen=before)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v996_dec17/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v996_dec17')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
