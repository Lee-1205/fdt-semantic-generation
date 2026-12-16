"""V878. Word categories from a token table and a self-excluding reader. No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v878_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 2264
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
            if owned_output_bytes(self.out)>280*2**20:raise OSError('artifact cap')
            io.atomic_json(self.out/'progress.json',dict(memory=watch.stats,rows=i,calls=self.calls,updates=getattr(self,'step',0),phase=getattr(self,'phase','initial'),time=time.time(),pid=os.getpid()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--preflight',action='store_true')
    a=ap.parse_args();p=io.load_json(a.plan);out=a.output.resolve();pre=a.preflight
    if not __debug__:raise ValueError('asserts required')
    assert p['schema']=='ed_v878_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v878_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==2040 and p['train_rows']==2436 and p['solve_cap']==0
    assert p['max_calls']==2264 and p['upper_calls']==2264 and p['wall_seconds']==900 and p['rows']==3738
    assert p['max_output_bytes']==300*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V878_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==97440 and p['epochs']==10 and p['seed']==1623
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1623);random.seed(1623);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[255,510]
    for f,h in p['files'].items():assert sha(f)==h,f
    from model_ed_v780 import Codec as Base,pieces
    from model_ed_v784 import Codec
    import gc
    from shard_ed_v747 import chunks
    assert p['exact']==p['gold_condition']==False and p['token_cap']==5040
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.125)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    from model_ed_v878 import Sense,batches
    assert p['contract']=='memory_read_v1' and not any(Path(name).name=='gold.json' for name in p['files'])
    assert p['variants']==['diffuse','uniform','diffuse_aux','uniform_aux'] and p['keep']==[255,510] and p['batch']==48
    np.random.seed(1623)
    z=np.load(p['features'],allow_pickle=False)
    offsets=torch.from_numpy(z['offsets']).long()
    lengths=offsets.diff().tolist()
    assert len(lengths)==3738 and max(lengths)==105 and int(offsets[2436])==44560
    with torch.no_grad():
        table=torch.load(p['base'],weights_only=True,mmap=True,map_location='cpu')['table'][0]
        data=io.load_json(p['input'])
        ids=torch.tensor([t for row in data for t in row],dtype=torch.long)
        assert len(ids)==51838 and table.shape==(199998,128) and list(map(len,data))==lengths
        counts=torch.bincount(ids[:44560],minlength=199998)
        h=torch.cat((table[ids].float(),counts[ids,None].float()),dim=1).to(dev)
        assert h.shape==(51838,129) and torch.isfinite(h).all()
        del table
    K,V=[torch.from_numpy(z[name])for name in ('anchors','prior')]
    order=batches(lengths)
    labels=io.load_json(p['train'])
    assert len(labels)==9204 and max(i for i,j,y in labels)==2435 and all(0<=j<lengths[i] and 0<=y<40 for i,j,y in labels)
    gold=torch.full((2436,105),-1,dtype=torch.long)
    for i,j,y in labels:
        assert gold[i,j]<0
        gold[i,j]=y
    # No memberships, labels, isolated controls or document identities are passed as features.
    def padded(rows):
        n=max(lengths[i]for i in rows)
        starts=offsets[rows,None]
        k=torch.arange(n)[None,:]
        mask=k<torch.tensor([lengths[i]for i in rows])[:,None]
        return h[(starts+k).masked_fill(~mask,0).to(dev)],mask.to(dev)
    def make(arm):
        torch.manual_seed(819)
        model=Sense(K,V,arm).to(dev)
        special=[t for t in (model.K,model.V,model.cl)if t.requires_grad]
        other=[t for t in model.parameters() if t.requires_grad and all(t is not a for a in special)]
        opt=torch.optim.AdamW([dict(params=other,lr=.00065),dict(params=special,lr=.006)],weight_decay=.01,foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in model.parameters()if t.requires_grad}
        return model,opt
    def step(model,opt,b):
        m.charge('probe' if pre else 'train')
        group=order[b];x,mask=padded(group)
        y=gold[group,:mask.size(1)].to(dev)
        model.train()
        for g,lr in zip(opt.param_groups,[.00065,.006]):
            g['lr']=lr*(.2+.8*math.cos(b/510*math.pi/2)**2)
        pred,direct,kp,kc,ix,mass,q,zout,form,ctx,*_=model(x,mask)
        def ce(v):return F.cross_entropy(v.flatten(0,1),y.flatten(),ignore_index=-1)
        main=ce(pred)
        context=ce(ctx)
        value=.65*main+.15*ce(kp)+.10*ce(direct)+.10*context
        has_peer=(mask.sum(1)>1)[:,None]&(y>=0)
        if model.arm.endswith('_aux'):
            value=value+.25*F.cross_entropy(kc[has_peer],y[has_peer])
        assert torch.isfinite(value) and value.item()<40
        value.backward()
        assert all(t.requires_grad==(t.grad is not None) for t in model.parameters())
        if b==0:
            assert model.context[0].weight.grad.norm()>0 and model.V.grad.norm()>0 and model.value.weight.grad.norm()>0
            assert model.form[0].weight.grad.norm()>0 and model.writer[0].weight.grad.norm()>0
            if model.K.requires_grad:assert model.K.grad.norm()>0
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        return [float(value.detach()),float(main.detach()),float(norm),int((y>=0).sum()),float(context.detach())]
    def snapshot(model,opt,history):
        rng=np.random.get_state()
        return dict(plan=sha(a.plan),base=p['control'],features=p['files'][p['features']],arm=model.arm,
            step=len(history),cursor=len(history),epoch=len(history)//51,order=order,
            answers=sum(t[3]for t in history),rows=sum(map(len,order[:len(history)])),permutation=None,
            model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=history,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step,ownership=[ [next(n for n,x in model.named_parameters() if x is t)for t in g['params']]for g in opt.param_groups],phase_step=len(history)%51,decay='cosine510',dtype='fp32')
    def restore(s):
        assert s['answers']==sum(t[3]for t in s['history']) and s['phase_step']==len(s['history'])%51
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
            x,mask=padded([2436,2450]);model.eval()
            with torch.no_grad():
                m.charge('probe');r=model(x,mask)
                x[1].zero_();m.charge('probe');t=model(x,mask)
                assert all(torch.equal(v[0],w[0])for v,w in zip(r,t)) and torch.isfinite(r[0]).all()
                assert r[0].shape==(*mask.shape,40)
                center=int(mask[0].sum())//2
                x[0,center,:]=0.
                m.charge('probe');test=model(x,mask)
                assert torch.equal(r[11][0,center],test[11][0,center])
                assert not torch.equal(r[10][0,center],test[10][0,center])
                assert (r[14][mask]>0).all()
                if arm.startswith('uniform'):
                    assert torch.allclose(r[3][0,center],test[3][0,center],rtol=1e-5,atol=2e-6)
                else:
                    assert not torch.equal(r[3][0,center],test[3][0,center])
        print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,temporary_steps=12,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized(),calls=m.calls)))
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
    def evaluate(model,stepnum):
        model.eval()
        sel=io.load_json(p['select'])
        idx=[(i,j)for i,j,k,t in sel]+[(k,t)for i,j,k,t in sel]
        assert len(idx)==2588 and all(i>=2436 and j<lengths[i]for i,j in idx)
        todo=sorted(set(i for i,_ in idx),key=lengths.__getitem__)
        assert len(todo)==1302
        dest={i:[]for i in todo}
        for d,(i,j) in enumerate(idx):dest[i].append((d,j))
        packed={}
        for b in range(0,len(todo),48):
            group=todo[b:b+48];x,mask=padded(group)
            m.charge('infer')
            values=model(x,mask)
            take=np.array([(t,r,j)for r,i in enumerate(group)for t,j in dest[i]])
            for n,v in zip(('pred','query_logits','kp','kc','ix','wt','query','z','form','ctx','lex','ctx_vector','permuted','no_prior','kc_norm'),values):
                if n not in packed:packed[n]=np.empty((len(idx),v.size(-1)),np.int16 if n=='ix'else np.float32)
                packed[n][take[:,0]]=v[take[:,1],take[:,2]].cpu().numpy()
        assert all(np.isfinite(v).all()for v in packed.values()) and np.allclose(packed['wt'].sum(1),1,atol=1e-6)
        f=out/(model.arm+'_'+str(stepnum)+'.npz')
        with f.open('xb')as fd:np.savez(fd,**packed)
        report['exports'][f.name]=sha(f)
    for arm in p['variants']:
        m.phase='training';m.progress(m.rows)
        model,opt=make(arm)
        history=[];start_keys=state_sha(model.K)
        for b in range(len(order)):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=len(order[b])
            if b+1 in p['keep']:
                model,opt=save(model,opt,history)
                assert start_keys!=state_sha(model.K)
                m.phase='readout';m.progress(m.rows)
                evaluate(model,b+1)
                m.phase='training';m.progress(m.rows)
        assert sum(x[3]for x in history)==92040
        report['arms'][arm]=dict(updates=len(history),trainable=sum(t.numel()for t in model.parameters()if t.requires_grad),
            mean_CE=[np.mean([x[1]for x in history[i:i+51]]).item()for i in range(0,510,51)])
    assert m.step==2040 and m.rows==97440 and m.calls['infer']==224 and m.calls['train']==2040
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v878_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v878_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
