"""V1343. Matched supervision for observed and absent natural English arguments."""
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
        self.stop=(P/'research/artifacts/ed_v1343_dec17/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=14 if pre else 4320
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
        if self.charges%24==0:self.progress(self.rows)
    def progress(self,i):
        self.rows=i
        self.check()
        if shutil.disk_usage(P).free<102*2**30:raise OSError('floor')
        if not self.pre:
            if torch.cuda.is_initialized():watch.stats.update(gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),gpu_peak=torch.cuda.max_memory_reserved())
            if owned_output_bytes(self.out)>174*2**20:raise OSError('artifact cap')
            io.atomic_json(self.out/'progress.json',dict(memory=watch.stats,rows=i,calls=self.calls,updates=getattr(self,'step',0),phase=getattr(self,'phase','initial'),time=time.time(),pid=os.getpid()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--preflight',action='store_true')
    args=ap.parse_args();p=io.load_json(args.plan);out=args.output.resolve();pre=args.preflight
    if not __debug__:raise ValueError('asserts required')
    assert p['schema']=='ed_v1343_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v1343_dec17'
    assert p['authorized']==(not pre) and p['max_attempts']==3864 and p['train_rows']==10281 and p['solve_cap']==0
    assert p['max_calls']==4320 and p['upper_calls']==4320 and p['wall_seconds']==900 and p['rows']==3557
    assert p['max_output_bytes']==192*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==14
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V1343_PLAN']==sha(args.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(args.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==246744 and p['epochs']==12 and p['seed']==1146
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1146);random.seed(1146);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[483,1932]
    for f,h in p['files'].items():assert sha(f)==h,f
    assert p['exact']==p['gold_condition']==False and p['token_cap']==159
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.18)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)



    from model_ed_v1343 import Binding,objective,predict,targets
    assert p['contract']=='partial_roles' and p['variants']==['partial','null']and p['batch']==64
    np.random.seed(1146)
    A=P/'research/artifacts'
    panels=['dev','transfer','swap']
    conditions=['normal','noC','noP','rotateC']
    assert p['conditions']==conditions
    labels=torch.from_numpy(np.load(p['features'],allow_pickle=False)['target']).long()
    order=torch.from_numpy(np.load(p['order'],allow_pickle=False)['order']).long()
    assert tuple(labels.shape)==(177184,5)and tuple(order.shape)==(12,10281)
    assert all(torch.equal(torch.sort(q).values,torch.arange(10281))for q in order)
    packs={}
    for name,n in zip(['fit']+panels,[10281,2001,1392,164]):
        with np.load(A/('ed_v1145_dec17/'+name+'.npz'),allow_pickle=False)as f:
            assert set(f)=={'X','o'}
            x=torch.from_numpy(f['X'])
            o=torch.from_numpy(f['o']).long()
        assert tuple(x.shape)==(int(o[-1]),337)and o[0]==0 and len(o)==n+1
        assert all(t.isfinite().all() for t in x.split(1024))and o.diff().min()>0 and o.diff().max()<=159
        packs[name]=[x,o]
        m.check()
    meta=io.load_json(A/'ed_v1144_dec17/classes.json')
    assert meta['rel'][36]=='nsubj'and meta['rel'][40]=='obj'and meta['pos'][15]=='VERB'
    labels=torch.from_numpy(targets(labels.numpy(),packs['fit'][1].numpy()))
    assert (labels[:,5]>=0).sum()==10296 and (labels[:,6]>=0).sum()==8560
    def frozen():return state_sha([labels,packs,order])
    before=frozen()
    def make(arm):
        torch.manual_seed(1146)
        net=Binding(arm).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.01,foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in net.parameters()}
        return net,opt
    def get(name,r,condition='normal'):
        x,o=packs[name]
        left=o[r];size=o[r+1]-left
        k=torch.arange(max(3,int(size.max())))[None,:]
        mask=k<size[:,None]
        seq=left[:,None]+k.minimum(size[:,None]-1)
        v=x[seq]*mask.unsqueeze(-1)
        if condition=='noC':v[:,:,241:]=0
        elif condition=='noP':v[:,:,:192]=0
        elif condition=='rotateC':
            # Move only C within each valid sentence. P, grammar, lengths and padding stay fixed.
            other=left[:,None]+(k+(size[:,None]//2))%size[:,None]
            v[:,:,241:]=x[other,241:]*mask.unsqueeze(-1)
        else:assert condition=='normal'
        return v.to(dev),mask.to(dev),seq
    def batch(b):
        ep,j=divmod(b,161)
        r=order[ep,j*64:(j+1)*64]
        x,ms,seq=get('fit',r)
        return x,ms,labels[seq].to(dev)
    def step(net,opt,b):
        net.train()
        for g in opt.param_groups:g['lr']=.0016*min(1,(b+1)/70)*(.12+.88*math.cos(b/1932*math.pi/2)**2)
        x,ms,y=batch(b)
        m.charge('probe'if pre else 'train')
        out=net(x,ms)
        loss,parts=objective(out,ms,y,net.arm)
        assert loss.isfinite()and -.0001<loss.item()<65 and parts.isfinite().all()
        loss.backward()
        if b==1:
            # The two rows of supervision are independent of all test inputs.
            assert parts.shape==(8,)and parts[6]>0 and (parts[7]>0)==(net.arm=='null')

            for n,t in net.named_parameters():
                assert t.grad is not None and torch.isfinite(t.grad).all(),n
            assert all(float(t.weight.grad.norm())>0 for t in [net.prior,net.context,net.gram,net.factor,net.event])
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        act=((y[:,:,0]>=0)&ms)
        correct=(out[1].argmax(-1).transpose(1,2)==y[:,:,:2]).all(-1)&act
        return [float(loss.detach()),float(norm),int(ms.sum()),len(y),int(act.sum()),int(correct.sum()),*parts.cpu().tolist()]
    def snapshot(model,opt,h):
        rng=np.random.get_state()
        return dict(arm=model.arm,plan=sha(args.plan),features=[p['files'][p[k]]for k in ('features','order')],step=len(h),cursor=len(h),epoch=len(h)//161,order=order,attempt=len(h),successful=len(h),
            rows=sum(t[3]for t in h),model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=h,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step,ownership=[[next(n for n,x in model.named_parameters()if x is t)for t in g['params']]for g in opt.param_groups],
            decay='warmup70_cosine1932',dtype='fp32',frozen=before)
    def restore(s):
        assert s['plan']==sha(args.plan) and torch.equal(s['order'],order)and s['cursor']==len(s['history']) and s['frozen']==before
        assert s['attempt']==s['successful']==s['cursor'] and s['accum']==0 and s['completed']==m.step
        if not pre:assert s['calls']==m.calls and s['cursor']<=1932 and s['phase']=='after_update'
        model,opt=make(s['arm'])
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['cpu'])
        if not pre:torch.cuda.set_rng_state(s['gpu'])
        random.setstate(s['python'])
        name,z,*more=s['numpy'];np.random.set_state((name,np.array(z,dtype=np.uint32),*more))
        return model,opt
    m.step=0

    if pre:
        # One actual batch: new targets may change the role objective but cannot
        # alter event or auxiliary supervision. Analytic two-choice mass identity.
        probe=torch.tensor([[.2,-.8],[1.,.1]],dtype=torch.float64)
        nll=F.cross_entropy(F.pad(probe,(0,1)),torch.tensor([0,2]),reduction='sum')
        assert torch.allclose(nll,F.cross_entropy(probe[:1],torch.tensor([0]))+F.softplus(-probe[0].logsumexp(0))+F.softplus(probe[1].logsumexp(0)))
        assert len(batch(160)[1])==41 and len(batch(161)[1])==64
        assert (batch(0)[2][:,:,0]<0).all()
        for arm in p['variants']:
            model,opt=make(arm)
            assert state_sha(model.state_dict())=='095f9395fda81e01e65332a8eb505e2110d3c170b4519b6e30879d55ee5e25cd'
            row=step(model,opt,0);m.step+=1
            buf=BytesIO();torch.save(snapshot(model,opt,[row]),buf);buf.seek(0)
            want=step(model,opt,1)
            other,oo=restore(torch.load(buf,weights_only=True))
            got=step(other,oo,1)
            assert want==got and state_sha(model.state_dict())==state_sha(other.state_dict()) and state_sha(opt.state_dict())==state_sha(oo.state_dict())
            with torch.no_grad():
                model.eval()
                sample,ms,t=batch(160)
                m.charge('probe');out=model(sample,ms)
                assert all(torch.isfinite(u).all()for u in out)
                assert objective(out,ms,t,arm)[0].isfinite()
                assert predict(out,ms)['indices'].shape==(int(ms.sum()),2,2)
                m.charge('probe');rev=model(sample.flip(0),ms.flip(0))
                assert all(torch.allclose(a,b.flip(0),atol=2.e-5,rtol=1.e-5)for a,b in zip(out,rev))
                x0,v0,_=get('dev',torch.arange(20))
                m.charge('probe');test=model(x0,v0)
                m.charge('probe');pad=model(F.pad(x0,(0,0,0,9)),F.pad(v0,(0,9)))
                n=x0.size(1)
                assert torch.allclose(test[0],pad[0][:,:n],atol=2.e-5)
                assert torch.allclose(test[1],pad[1][:,:,:n,:n],atol=2.e-5)
            del model,other,opt,oo,buf
        assert before==frozen()and m.calls['probe']==14
        print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,temporary_steps=6,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized(),calls=m.calls)))
        print('CPU_PREFLIGHT_PASS')
        return
    # Do not start optimizer activity until the independent owner has captured identity.
    for _ in range(120):
        if (out/'STOP').exists():raise InterruptedError('STOP at startup')
        m.check()
        if (io.load_json(out/'state.json')or {}).get('actual',{}).get('ProcessId')==os.getpid():break
        time.sleep(.1)
    else:raise RuntimeError('unverified worker identity')
    report=dict(plan_SHA=sha(args.plan),calls=m.calls,exports={},base_updates=0,arms={})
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


    seeds=[]
    for arm in p['variants']:
        model,opt=make(arm);seeds.append(state_sha(model.state_dict()))
        assert seeds[-1]=='095f9395fda81e01e65332a8eb505e2110d3c170b4519b6e30879d55ee5e25cd'
        m.phase='training';m.progress(m.rows);history=[]
        for b in range(1932):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=history[-1][3]
            if b+1 in p['keep']:model,opt=save(model,opt,history)
        track=np.asarray(history).reshape(12,161,14)
        assert np.all(track[:,:,2:5].sum(1)==[177184,10281,4676])
        report['arms'][arm]=dict(allocated=sum(t.numel()for t in model.parameters()),history=track.sum(1).tolist())
        model.eval();m.phase='decode';m.progress(m.rows)
        with torch.no_grad():
            predictions={}
            for name in panels:
                n=len(packs[name][1])-1
                for cond in conditions:
                    rows=[]
                    for j in range(0,n,64):
                        x,ms,_=get(name,torch.arange(j,min(j+64,n)),cond)
                        m.charge('infer' if cond=='normal' else 'control')
                        output=model(x,ms)
                        assert all(torch.isfinite(u).all()for u in output)
                        rows.append(predict(output,ms))
                    for k in rows[0]:
                        val=torch.cat([r[k]for r in rows])
                        if cond!='normal'and k in ('parent','rel','pos'):continue
                        assert len(val)==packs[name][1][-1]
                        predictions[name+'_'+cond+'_'+k]=val.cpu().numpy()
            file=Path(p['output'])/(arm+'.npz')
            with file.open('xb')as f:np.savez(f,**predictions)
            report['exports'][file.name]=sha(file)
    assert seeds[0]==seeds[1]=='095f9395fda81e01e65332a8eb505e2110d3c170b4519b6e30879d55ee5e25cd'
    report.update(seeds=seeds)
    assert m.rows==246744 and m.step==m.calls['train']==3864 and m.calls['infer']==114 and m.calls['control']==342
    assert before==frozen()
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats,frozen=before)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v1343_dec17/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v1343_dec17')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
