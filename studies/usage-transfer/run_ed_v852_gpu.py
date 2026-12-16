"""V852. Induce predicate distributions from 512 examples. A labels only. No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v852_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 6502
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
    assert p['schema']=='ed_v852_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v852_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==864 and p['train_rows']==768 and p['solve_cap']==0
    assert p['max_calls']==6502 and p['upper_calls']==6502 and p['wall_seconds']==900 and p['rows']==2834
    assert p['max_output_bytes']==300*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V852_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==27648 and p['epochs']==12 and p['seed']==1623
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1623);random.seed(1623);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[144,288]
    for f,h in p['files'].items():assert sha(f)==h,f
    from model_ed_v784 import pieces
    from model_ed_v784 import Codec
    import gc
    from shard_ed_v747 import chunks
    assert p['exact']==p['gold_condition']==False and p['token_cap']==1024
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.125)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    from model_ed_v852 import Binder,schedule,vocabulary,counts
    np.random.seed(1623)
    assert p['variants']==['usage','mixed','inverse'] and p['epochs']==12 and p['batch']==32
    X=io.load_json(p['input'])
    web=io.load_json(p['web_input'])[2436:2872]
    t=io.load_json(p['train'])+io.load_json(p['new_train'])
    X+=io.load_json(p['new_input'])
    Z=np.load(p['extra'])
    U=io.load_json(p['readings'])
    X+=U[512:]
    pair=io.load_json(p['locs'])
    mixed=io.load_json(p['mix'])
    assert len(pair)==p['usage_pairs']==512 and p['ridge']==.04
    fresh=np.load(p['fresh'])
    assert len(t)==768 and len(X)==2834 and len(web)==436
    order=schedule()
    labels=torch.tensor(t,dtype=torch.long,device=dev)
    Y=np.load(p['features']);W=np.load(p['web'])
    off=Y['offsets'];offweb=W['offsets'][2436:2873]
    rows=X+web
    lengths=list(map(len,rows))
    offsets=np.cumsum([0]+lengths)
    assert np.array_equal(off,offsets[:1783]) and np.array_equal(offweb-offweb[0],offsets[2834:]-81521)
    assert max(lengths[:960])==12 and off[-1]==44302
    assert np.array_equal(Z['offsets'],offsets[1782:2659]-44302) and max(lengths[1782:2358])==17
    assert np.array_equal(fresh['offsets'][512:]-3840,offsets[2658:2835]-73121)
    train_ids={u for x in X[:192]+X[1782:2358]for u in x}
    assert not any(U[i][pair[i][1]] in train_ids for i in range(192,512))
    fixed=np.concatenate((Y['dcode'],Z['dcode'],fresh['dcode'][3840:]))
    with torch.no_grad():
        table=torch.load(p['base'],weights_only=True,mmap=True,map_location='cpu')['table'][0].to(dev)
        table_hash=state_sha(table)
        raw=np.concatenate((Y['h'],Z['h'],fresh['h'][3840:],W['h'][offweb[0]:offweb[-1]]))
        h=torch.from_numpy(raw).to(dev)
        ids=torch.tensor([x for row in rows for x in row],device=dev)
        assert h.shape==(86545,1536)and h.isfinite().all()and table.shape==(199998,128)
        h=torch.cat((h,table[ids].to(dtype=h.dtype)),-1)
        del ids,raw
    seedstate=torch.load(p['parent'],weights_only=True,map_location='cpu')['model']
    parent_sha=state_sha(seedstate)
    flip=[]
    def padded(gg):
        L=max(lengths[i]for i in gg)
        assert len(gg)*L<=1024
        j=torch.arange(L)[None,:]
        valid=j<torch.tensor([lengths[i]for i in gg])[:,None]
        where=torch.tensor(offsets[gg])[:,None]+j
        return h[where.masked_fill(~valid,0).to(dev)],valid.to(dev)
    def make(arm,write=True):
        torch.manual_seed(852)
        net=Binder(seedstate,arm).to(dev)
        assert state_sha({k:v for k,v in net.state_dict().items()if k in seedstate})==parent_sha
        if write:
            context=counts(U[:512],pair,mixed,arm)
            m.charge('probe' if pre else 'control')
            ids0,verbs,targets=context
            val=net.induce(table,ids0,targets)
            assert math.isfinite(val)
        tune=[q for n,q in net.named_parameters()if q.requires_grad and n in seedstate]
        top=[q for n,q in net.named_parameters()if q.requires_grad and n not in seedstate]
        assert not tune
        opt=torch.optim.AdamW([dict(params=top,lr=.003)],weight_decay=.01,foreach=False)
        assert {id(x)for g in opt.param_groups for x in g['params']}=={id(x)for x in net.parameters()if x.requires_grad}
        return net,opt
    def step(model,opt,b):
        g=order[b]
        xx,mask=padded([i if i<192 else 1782+i-192 for i in g])
        tags=labels[g]
        v,j,a,l,c,s,y=tags.T
        r=torch.arange(len(g),device=dev)
        model.train()
        for pg,lr in zip(opt.param_groups,[.003]):pg['lr']=lr*(.2+.8*math.cos(b/288*math.pi/2)**2)
        m.charge('probe' if pre else 'train')
        noun,edge,gate,code,channel,local,*_=model(xx,mask)
        classes=torch.full_like(mask,2,dtype=torch.long)
        for loc,cl in [(j,a),(l,c)]:
            sel=loc>=0
            classes[r[sel],loc[sel]]=cl[sel]
        active=mask&(classes<2)
        nouns=.7*F.cross_entropy(noun[active],classes[active])+.3*F.cross_entropy(noun[mask&~active],classes[mask&~active])
        pos=s.ge(0)&s.lt(2)
        rr=r[pos];where=v[pos]
        edits=torch.zeros_like(mask);edits[rr,where]=True
        gate_loss=.4*F.softplus(-gate[edits]).mean()+.3*F.softplus(gate[mask&~edits]).mean()+.3*F.softplus(gate[s==2,v[s==2]]).mean()
        bind=F.cross_entropy(edge[rr,where],j[pos])
        private=F.cross_entropy(local[rr,where],s[pos])
        m.charge('probe' if pre else 'train')
        logits=vocabulary(code[rr,where],table)
        ce=F.cross_entropy(logits,y[pos])
        meaning=F.nll_loss(channel[rr,where].clamp_min(1e-8).log(),s[pos])
        val=ce+gate_loss+nouns+bind+.5*private+.5*meaning
        assert bool(torch.isfinite(val))and float(val.detach())<90
        val.backward()
        assert all(t.requires_grad==(t.grad is not None)for t in model.parameters())
        if b==0:
            assert all(t.grad.norm()>0 for t in [model.noun[1].weight,model.language.weight,model.dep.weight])
            assert model.K.grad is None and model.att.weight.grad is None
            assert model.V.grad is None and model.usage.weight.grad.norm()>0
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert grad>0
        opt.step();opt.zero_grad(set_to_none=True)
        return [float(x.detach()) for x in [ce,nouns,bind,gate_loss,private,meaning,grad]]
    def snapshot(model,opt,history):
        rng=np.random.get_state()
        return dict(plan=sha(a.plan),base=p['control'],features=[p['files'][p[key]] for key in ('features','extra','fresh')],arm=model.arm,
            step=len(history),cursor=len(history),epoch=len(history)//24,order=order,
            answers=20*len(history),rows=32*len(history),permutation=flip,
            model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=history,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step)
    def restore(s):
        assert s['plan']==sha(a.plan) and s['order']==order and s['permutation']==flip and s['cursor']==len(s['history'])
        model,opt=make(s['arm'],False)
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
            x,mask=padded([1790,1791]);model.eval()
            with torch.no_grad():
                m.charge('probe');r=model(x,mask)
                x[1].zero_();m.charge('probe');t=model(x,mask)
                assert all(torch.equal(v[0],w[0])for v,w in zip(r,t)) and torch.isfinite(r[0]).all()
        print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,temporary_steps=9,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized(),calls=m.calls)))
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
    def choose(x):
        chosen=[]
        for tile in x.split(128):
            m.charge('control')
            logits=vocabulary(tile,table)
            assert logits.isfinite().all()
            chosen.append(logits.argmax(1))
        return torch.cat(chosen).cpu().numpy().astype(np.int32)
    @torch.no_grad()
    def evaluate(model,stepnum):
        model.eval()
        total=81521
        dense={k:np.empty((total,r),np.float32)for k,r in [('noun',3),('channel',3),('local',3),('mass',8),('att',1),('gate',1)]}
        arg=np.empty(total,np.int32)
        codes=np.empty((total,128),np.float32)
        ix=np.empty((total,8),np.int16)
        packets=np.empty((total,20),np.float32)
        webpred=np.empty((5024,40),np.float32);webgate=np.empty(5024,np.float32)
        for web_only,indices in [(False,range(2834)),(True,range(2834,3270))]:
            for gg,L in pieces(sorted(indices,key=lengths.__getitem__),lengths,cap=1024):
                x,mask=padded(gg)
                m.charge('infer')
                noun,edge,gate,code,channel,private,i,w,kp,kc,ev=model(x,mask)
                dst=np.concatenate([np.arange(offsets[j],offsets[j+1])for j in gg])
                if web_only:
                    webpred[dst-total]=model.decode(kp[mask]+kc[mask]).cpu().numpy()
                    webgate[dst-total]=gate[mask].cpu().numpy()
                    continue
                val,jj=edge.softmax(-1).max(-1)
                for k,tensor in [('noun',noun.softmax(-1)),('channel',channel),('local',private.softmax(-1)),('mass',w),('att',val.unsqueeze(-1)),('gate',gate.unsqueeze(-1))]:
                    dense[k][dst]=tensor[mask].cpu().numpy()
                arg[dst]=jj[mask].cpu().numpy()
                ix[dst]=i[mask].cpu().numpy()
                packets[dst]=ev[mask].cpu().numpy()
                codes[dst]=code[mask].cpu().numpy()
        # Change the two modeled meanings before language realization at every position.
        # No reference, edit position or object labels here.
        m.charge('probe')
        flip=model.express(torch.from_numpy(dense['channel'][:,[1,0,2]]).to(dev))
        cand=choose(torch.from_numpy(codes).to(dev));other=choose(flip)
        active=dense['gate'].ravel()>0
        dense.update(candidate=cand,flipped=other,pred=np.where(active,cand,base),
                     web=webpred,webgate=webgate,ix=ix,arg=arg,evidence=packets)
        assert all(np.isfinite(x).all()for x in dense.values())
        assert np.allclose(dense['mass'].sum(-1),1,atol=1e-5)
        f=out/(model.arm+'.npz')
        with f.open('xb')as fd:np.savez(fd,**dense)
        report['exports'][f.name]=sha(f)
    with torch.inference_mode():
        m.phase='fixed';base=choose(torch.from_numpy(fixed).to(dev))
        f=out/'base.npy'
        with f.open('xb')as fd:np.save(fd,base)
        report['exports'][f.name]=sha(f)
    for arm in p['variants']:
        m.phase='training';m.progress(m.rows)
        model,opt=make(arm)
        history=[];start_keys=state_sha(model.K)
        for b in range(len(order)):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=32
            if b+1 in p['keep']:
                model,opt=save(model,opt,history)
                assert start_keys==state_sha(model.K)
                assert all(torch.equal(t.cpu(),seedstate[n])for n,t in model.state_dict().items()if n in seedstate and n!='V')
                assert torch.equal(model.V.cpu(),seedstate['V'])
                m.phase='readout';m.progress(m.rows)
                if b+1==288:evaluate(model,b+1)
                m.phase='training'
        assert len(history)==288 and state_sha(seedstate)==parent_sha
        report['arms'][arm]=dict(updates=len(history),trainable=sum(t.numel()for t in model.parameters()if t.requires_grad),
            means=np.asarray(history).reshape(12,24,7).mean(1).tolist())
    assert m.step==864 and m.rows==27648 and m.calls==dict(infer=309,train=1728,control=4462,probe=3)
    assert table_hash==state_sha(table)
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v852_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v852_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
