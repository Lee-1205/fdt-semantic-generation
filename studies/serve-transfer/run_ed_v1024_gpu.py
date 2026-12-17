"""V1024. Reported events, cue diversity, paired controlled arms."""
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
        self.stop=(P/'research/artifacts/ed_v1024_dec17/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=10 if pre else 1704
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
    args=ap.parse_args();p=io.load_json(args.plan);out=args.output.resolve();pre=args.preflight
    if not __debug__:raise ValueError('asserts required')
    assert p['schema']=='ed_v1024_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v1024_dec17'
    assert p['authorized']==(not pre) and p['max_attempts']==1536 and p['train_rows']==8192 and p['solve_cap']==0
    assert p['max_calls']==1704 and p['upper_calls']==1704 and p['wall_seconds']==900 and p['rows']==5632
    assert p['max_output_bytes']==480*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==10
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V1024_PLAN']==sha(args.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(args.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==196608 and p['epochs']==12 and p['seed']==1019
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1019);random.seed(1019);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[192,768]
    for f,h in p['files'].items():assert sha(f)==h,f
    assert p['exact']==p['gold_condition']==False and p['token_cap']==22
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.18)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)



    from model_ed_v1024 import Report,objective
    assert p['contract']=='reported_event' and p['batch']==128 and p['variants']==['narrow','broad']
    np.random.seed(1019)
    A=P/'research/artifacts'
    with np.load(p['features'])as f:
        labels=[torch.from_numpy(f[k]).long()for k in ['role','aux','target']]
    with np.load(p['order'])as f:order=torch.from_numpy(f['order']).long()
    table=torch.from_numpy(np.load(A/'ed_v1017_dec17/table.npz')['value']).float()
    assert table.shape==(20309,98)
    assert all(len(t)==8192 for t in labels) and tuple(order.shape)==(12,8192)
    assert all(torch.equal(torch.sort(q).values,torch.arange(8192))for q in order)
    tests=["seen","names","clues","syntax","both","swap","neg","count","day","passive","sense"]
    packs={}
    for k in p['variants']+tests:
        a=torch.from_numpy(np.load(A/('ed_v1023_dec17' if k in p['variants'] else 'ed_v1018_dec17')/(k+'.npy')))
        assert tuple(a.shape)==(8192 if k in p['variants']else 512,22,388)
        assert a.isfinite().all() and torch.all(a[:,0].abs().sum(1)>0)
        packs[k]=a
    def frozen():return state_sha([labels,packs,order,table])
    before=frozen()
    T=table.to(dev)
    def make(arm):
        torch.manual_seed(1019)
        net=Report(arm).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in net.parameters()}
        return net,opt
    def batch(b,arm):
        ep,j=divmod(b,64)
        at=order[ep,j*128:(j+1)*128]
        return packs[arm][at].to(dev,dtype=torch.float32),*[t[at].to(dev) for t in labels]
    def step(net,opt,b):
        net.train()
        for g in opt.param_groups:g['lr']=.003*(.2+.8*math.cos(b/768*math.pi/2)**2)
        x,role,aux,y=batch(b,net.arm)
        m.charge('probe'if pre else 'train')
        outs=net(x)
        loss,parts=objective(outs,role,aux,y,T)
        assert loss.isfinite() and -.0001<loss.item()<32
        loss.backward()
        if b==0:assert all(t.grad is not None and float(t.grad.norm())>0 for t in net.parameters())
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        loc,h,q=outs[1]
        return [float(loss.detach()),float(norm),int((h.argmax(1)==aux[:,0]).sum()),len(y),int((q.argmax(1)==aux[:,1]).sum()),int((loc.argmax(2)==role).all(1).sum()),*parts.detach().cpu().tolist()]
    def snapshot(model,opt,h):
        rng=np.random.get_state()
        return dict(arm=model.arm,plan=sha(args.plan),features=[p['files'][p[k]]for k in ('features','order')],step=len(h),cursor=len(h),epoch=len(h)//64,order=order,
            rows=sum(t[3]for t in h),model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=h,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step,ownership=[[next(n for n,x in model.named_parameters()if x is t)for t in g['params']]for g in opt.param_groups],
            decay='cosine768',dtype='fp32',frozen=before)
    def restore(s):
        assert s['plan']==sha(args.plan) and torch.equal(s['order'],order)and s['cursor']==len(s['history']) and s['frozen']==before
        model,opt=make(s['arm'])
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['cpu'])
        if not pre:torch.cuda.set_rng_state(s['gpu'])
        random.setstate(s['python'])
        name,z,*more=s['numpy'];np.random.set_state((name,np.array(z,dtype=np.uint32),*more))
        return model,opt
    m.step=0

    if pre:
        assert len(batch(63,'broad')[1])==len(batch(64,'narrow')[1])==128
        for arm in p['variants']:
            model,opt=make(arm)
            row=step(model,opt,0);m.step+=1
            buf=BytesIO();torch.save(snapshot(model,opt,[row]),buf);buf.seek(0)
            want=step(model,opt,1)
            other,oo=restore(torch.load(buf,weights_only=True))
            got=step(other,oo,1)
            assert want==got and state_sha(model.state_dict())==state_sha(other.state_dict()) and state_sha(opt.state_dict())==state_sha(oo.state_dict())
            with torch.no_grad():
                sample=packs['both'][:10].float()
                m.charge('probe');v,h,packet=model(sample)
                m.charge('probe');q=model(sample.flip(0))[0]
                assert (v-q.flip(0)).abs().max()<1.e-5 and v.shape==(10,20,98)and torch.isfinite(q).all()
                assert [tuple(a.shape) for a in packet]==[(10,5,98),(10,4),(10,2)]
                assert torch.equal(packet[0][:,:,-2:],torch.zeros(10,5,2))
                assert torch.isfinite(v@T.T).all()
            del model,other,opt,oo,buf
        assert before==frozen()and m.calls['probe']==10
        print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,temporary_steps=6,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized(),calls=m.calls)))
        print('CPU_PREFLIGHT_PASS')
        return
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
        m.phase='training';m.progress(m.rows);history=[]
        for b in range(768):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=history[-1][3]
            if b+1 in p['keep']:model,opt=save(model,opt,history)
        assert sum(z0[3] for z0 in history)==98304
        report['arms'][arm]=dict(allocated=sum(t.numel()for t in model.parameters()),history=np.asarray(history).reshape(12,64,9).sum(1).tolist())
        model.eval();m.phase='decode';m.progress(m.rows)
        with torch.no_grad():
            predictions={}
            def record(k,rows):
                for key in rows[0]:
                    predictions[k+'_'+key]=torch.cat([r[key]for r in rows]).cpu().numpy()
            def infer(k):
                key=k if k in tests else 'clues'
                rows=[]
                for j in range(0,512,128):
                    x=packs[key][j:j+128].to(dev,dtype=torch.float32)
                    if k=='nofield':x[:,:,384:]=0
                    if k=='nogroups':x[:,:,96:384]=0
                    if k=='lexical':x[:,:,96:]=0
                    if k=='rolled':x[:,:,384:]=x[:,:,384:].roll(1,0)
                    if k=='nosuffix':
                        # Mask all channels beyond the first twelve words. Length-dependent stress only.
                        x[:,12:]=0
                    m.charge('infer')
                    v,(loc,h,q),(roles,topic,pol)=model(x)
                    logits=v@T.T
                    assert torch.isfinite(logits).all()
                    rows.append(dict(tokens=logits.argmax(-1),role=loc.argmax(-1),roles=roles,topic=topic,pol=pol))
                record(k,rows)
            for k in tests+['nofield','nogroups','lexical','rolled','nosuffix']:infer(k)
            for k in ['swap','sense','day','count','neg']:
                rows=[]
                for j in range(0,512,128):
                    def get(key):return torch.from_numpy(predictions[key][j:j+128]).to(dev)
                    r=get('clues_roles').clone()
                    if k=='swap':r=r[:,[0,2,1,3,4]]
                    if k=='day':r[:,0]=get('day_roles')[:,0]
                    if k=='count':r[:,3]=get('count_roles')[:,3]
                    topic=get(('sense' if k=='sense'else 'clues')+'_topic')
                    pol=get(('neg' if k=='neg'else 'clues')+'_pol')
                    m.charge('control')
                    logits=model.decode((r,topic,pol))@T.T
                    assert torch.isfinite(logits).all()
                    rows.append(dict(tokens=logits.argmax(-1)))
                record('edit_'+k,rows)
            file=out/(arm+'.npz')
            with file.open('xb')as f:np.savez(f,**predictions)
            report['exports'][file.name]=sha(file)
    assert seeds[0]==seeds[1]
    report.update(seeds=seeds)
    assert m.rows==196608 and m.step==m.calls['train']==1536 and m.calls['infer']==128 and m.calls['control']==40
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
        m=P/('research/artifacts/ed_v1024_dec17/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v1024_dec17')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
