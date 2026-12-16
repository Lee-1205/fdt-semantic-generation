"""V890. Cross-word meaning from frozen prior and context channels. No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v890_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 3066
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
    assert p['schema']=='ed_v890_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v890_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==504 and p['train_rows']==2006 and p['solve_cap']==0
    assert p['max_calls']==3066 and p['upper_calls']==3066 and p['wall_seconds']==900 and p['rows']==3341
    assert p['max_output_bytes']==360*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V890_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==34440 and p['epochs']==6 and p['seed']==1623
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1623);random.seed(1623);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[126,252]
    for f,h in p['files'].items():assert sha(f)==h,f
    from model_ed_v780 import Codec as Base,pieces
    from model_ed_v784 import Codec
    import gc
    from shard_ed_v747 import chunks
    assert p['exact']==p['gold_condition']==False and p['token_cap']==7300
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.125)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    from model_ed_v890 import Factor,unit
    assert p['contract']=='factor_binding_v1' and not any(Path(name).name in ('gold.json','scoring.json','inputs.json')for name in p['files'])
    assert p['variants']==['factor','uniform'] and p['batch']==48 and p['other_count']==1896
    np.random.seed(1623)
    z=np.load(p['features'],allow_pickle=False)
    offsets=torch.from_numpy(z['offsets']).long()
    lengths=offsets.diff().tolist()
    assert len(lengths)==3341 and max(lengths)==105 and int(offsets[2006])==36838
    h=torch.from_numpy(z['packet']).to(dev)
    assert h.shape==(61223,384) and torch.isfinite(h).all()
    K,V=[torch.from_numpy(z[name])for name in ('anchors','prior')]
    extra=np.load(p['second'],allow_pickle=False)
    assert all(np.array_equal(z[k],extra[k])for k in ['prior','anchors'])
    h2=torch.from_numpy(extra['packet']).to(dev)
    off2=torch.from_numpy(extra['offsets']).long()
    len2=off2.diff().tolist()
    assert len(len2)==1896 and max(len2)==334 and h2.shape==(112162,384) and int(off2[864])==21752
    raw=torch.load(p['readout'],map_location='cpu',mmap=True,weights_only=True)
    table=raw['table'][0].to(dev).float().detach()
    assert table.shape==(199998,128)
    before=state_sha([K,V,h,h2,table])
    order=io.load_json(p['order'])
    assert len(order)==252
    for j in range(0,252,42):
        g,t=zip(*order[j:j+42])
        assert sorted(sum(g,[]))==list(range(2006))and sorted(sum(t,[]))==list(range(864))
    assert all(len(g)in(48,38)and len(t)in(20,21)for g,t in order)
    labels=io.load_json(p['train'])
    assert len(labels)==7559 and all(0<=i<2006 and 0<=j<lengths[i] and 0<=y<40 for i,j,y,l,d in labels)
    gold=torch.full((2006,105),-1,dtype=torch.long)
    for i,j,y,l,d in labels:
        assert gold[i,j]<0
        gold[i,j]=y
    special=torch.tensor(io.load_json(p['attributes']),dtype=torch.long)
    assert special.shape==(864,9) and (special[:,0]>=0).sum()==768
    def padded(rows,second=False):
        lens,ofs,pkt=(len2,off2,h2)if second else(lengths,offsets,h)
        n=max(lens[i]for i in rows)
        assert len(rows)*n<=p['token_cap']
        starts=ofs[rows,None]
        k=torch.arange(n)[None,:]
        mask=k<torch.tensor([lens[i]for i in rows])[:,None]
        return pkt[(starts+k).masked_fill(~mask,0).to(dev)],mask.to(dev)
    def make(arm):
        torch.manual_seed(819)
        model=Factor(K,V,arm).to(dev)
        special=[model.K,model.V,model.speak]
        other=[t for t in model.parameters()if t.requires_grad and all(t is not a for a in special)]
        opt=torch.optim.AdamW([dict(params=other,lr=.0012),dict(params=special,lr=.009)],weight_decay=.01,foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in model.parameters()if t.requires_grad}
        return model,opt
    def step(model,opt,b):
        model.train()
        group,extra_rows=order[b]
        x,mask=padded(group)
        y=gold[group,:mask.size(1)].to(dev)
        for g,lr in zip(opt.param_groups,[.0012,.009]):
            g['lr']=lr*(.2+.8*math.cos(b/252*math.pi/2)**2)
        kind='probe' if pre else 'train'
        m.charge(kind)
        pred=model(x,mask)
        def ce(v):return F.cross_entropy(v.flatten(0,1),y.flatten(),ignore_index=-1)
        main=ce(pred['main'])
        natural=.55*main+.20*ce(pred['lex'])+.25*ce(pred['context'])
        natural.backward()
        del pred
        xx,mm=padded(extra_rows,True)
        m.charge(kind)
        ans=model(xx,mm)
        # Labels and locations enter only after both predictions.
        keys=special[extra_rows]
        active=keys[:,0]>=0
        rows=torch.where(active)[0].to(dev)
        site,target,a1,a2,ref,y1,y2,yr,word=keys[active].to(dev).unbind(-1)
        yy=torch.zeros_like(mm,dtype=torch.long)
        yy[rows,a1]=1;yy[rows,a2]=2;yy[rows,ref]=yr+3;yy[rows,site]=5
        roles=F.cross_entropy(ans['role'][mm],yy[mm],weight=xx.new_tensor([.18,1.,1.,1.,1.,1.]))
        attributes=F.cross_entropy(torch.cat([ans['attr'][rows,a1],ans['attr'][rows,a2]]),torch.cat([y1,y2]))
        meaning=ans['meaning'][rows,site]
        assert torch.allclose(meaning.sum(1),torch.ones_like(target,dtype=xx.dtype),atol=1e-5)
        den=F.nll_loss(meaning.clamp_min(1.e-6).log(),target)
        # Vectors are learned with no candidate-ID input. Full vocabulary objective.
        m.charge(kind)
        scores=F.linear(model.verbalize(meaning),table)*44
        speak=F.cross_entropy(scores,word)
        focus=1.5*roles+.6*attributes+.5*den+.18*speak
        value=natural.detach()+focus.detach()
        assert torch.isfinite(value) and value.item()<65
        focus.backward()
        assert all(t.grad is not None for t in model.parameters())
        if b==0:
            assert model.form[0][0].weight.grad.norm()>0 and model.K.grad.norm()>0 and model.V.grad.norm()>0
            assert model.speak.grad.norm()>0 and model.roles[-1].weight.grad.norm()>0
            if model.arm=='factor':assert model.key.weight.grad.norm()>0
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        return [float(value.item()),float(main.detach()),float(norm),int((y>=0).sum()),float(roles.detach()),float(attributes.detach()),float(den.detach()),float(speak.detach()),len(rows)]
    def snapshot(model,opt,history):
        rng=np.random.get_state()
        return dict(plan=sha(a.plan),base=p['control'],features=[p['files'][p[k]]for k in ('features','second','train','attributes','readout')],arm=model.arm,
            step=len(history),cursor=len(history),epoch=len(history)//42,order=order,
            answers=sum(t[3]for t in history),rows=sum(len(g)+len(u)for g,u in order[:len(history)]),permutation=None,
            model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=history,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step,ownership=[ [next(n for n,x in model.named_parameters() if x is t)for t in g['params']]for g in opt.param_groups],phase_step=len(history)%42,decay='cosine252',dtype='fp32')
    def restore(s):
        assert s['answers']==sum(t[3]for t in s['history']) and s['phase_step']==len(s['history'])%42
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
            x,mask=padded([0,1],True);model.eval()
            with torch.no_grad():
                m.charge('probe');r=model(x,mask)
                x[1].zero_();m.charge('probe');t=model(x,mask)
                assert all(torch.equal(v[0],t[k][0])for k,v in r.items()) and torch.isfinite(r['main']).all()
                assert r['role'].shape==(*mask.shape,6)
                x,mask=padded([len2.index(334)],True)
                m.charge('probe');r=model(x,mask)
                assert r['meaning'].shape==(1,334,2) and torch.isfinite(r['role']).all()
                assert not torch.any(r['ref'].diagonal(dim1=1,dim2=2))
                assert not torch.any(r['read1'].triu())
        assert state_sha([K,V,h,h2,table])==before and m.calls['probe']==24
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
        idx=io.load_json(p['select'])
        assert len(idx)==3413 and all(2006<=i<3341 and 0<=j<lengths[i]for i,j in idx)
        todo=sorted(set(i for i,_ in idx),key=lengths.__getitem__)
        assert len(todo)==1335
        dest={i:[]for i in todo}
        for d,(i,j) in enumerate(idx):dest[i].append((d,j))
        packed={}
        for b in range(0,len(todo),48):
            group=todo[b:b+48];x,mask=padded(group)
            m.charge('infer')
            values=model(x,mask)
            take=np.array([(t,r,j)for r,i in enumerate(group)for t,j in dest[i]])
            for k in ['main','lex','context','ix','weights','kp','kc','role']:
                v=values[k]
                if k not in packed:packed[k]=np.empty((len(idx),v.size(-1)),np.int16 if k=='ix'else np.float32)
                packed[k][take[:,0]]=v[take[:,1],take[:,2]].cpu().numpy()
        del values
        assert all(np.isfinite(v).all()for v in packed.values()) and np.allclose(packed['weights'].sum(1),1,atol=1e-6)
        # All positions predicted, including untouched controls. Never select using gold.
        columns={}
        for b in range(0,1896,8):
            group=list(range(b,b+8))
            x,mask=padded(group,True)
            m.charge('infer')
            r=model(x,mask)
            for k in ['role','meaning','first','second','selector','read1','read2','ref','attr']:
                y=r[k]
                if k in ('read1','read2','ref'):y=y.argmax(-1,keepdim=True).to(torch.int16)
                columns.setdefault(k,[]).append(y[mask].cpu())
            del r
        cols={k:torch.cat(v)for k,v in columns.items()}
        assert len(cols['role'])==len(h2)and all(torch.isfinite(v).all()for v in cols.values())
        for k,v in cols.items():packed['task_'+k]=v.numpy()
        gate=cols['role'].argmax(1)==5
        active=torch.where(gate)[0]
        # Cap the number of proposed edits, fail closed on pathological mass editing.
        if len(active)>8192:raise ValueError('excessive edit activity')
        base=extra['emitted']
        assert len(base)==112162
        packed['active']=active.numpy()
        mu=cols['meaning'][active]
        # The donor control exchanges inferred semantic slots only at aligned indices;
        # unpaired lengths are left unchanged. No gold positions or labels.
        donor=torch.arange(len(base))
        for i in range(0,len(len2),2):
            if len2[i]!=len2[i+1]:continue
            l=int(off2[i]);n=len2[i];donor[l:l+n]+=n;donor[l+n:l+2*n]-=n
        for name,q in [('normal',mu),('inverted',mu.flip(-1)),('neutral',mu*0+.5),('paired',cols['meaning'][donor[active]])]:
            result=base.copy()
            margin=[]
            for j,x in enumerate(q.split(64)):
                if len(x)==0:continue
                m.charge('control')
                scores=F.linear(model.verbalize(x.to(dev)),table)*44
                assert torch.isfinite(scores).all()
                v=scores.topk(2,-1).values
                margin.append((v[:,0]-v[:,1]).cpu().numpy())
                result[active[64*j:64*j+len(x)].numpy()]=scores.argmax(1).cpu().numpy()
            packed['out_'+name]=result
            packed['margin_'+name]=np.concatenate(margin)if margin else np.zeros(0)
        f=out/(model.arm+'_252.npz')
        with f.open('xb')as fd:np.savez(fd,**packed)
        report['exports'][f.name]=sha(f)
        return len(active)
    for arm in p['variants']:
        m.phase='training';m.progress(m.rows)
        model,opt=make(arm)
        history=[];start_keys=state_sha(model.K)
        for b in range(len(order)):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=sum(map(len,order[b]))
            if b+1 in p['keep']:
                model,opt=save(model,opt,history)
                assert start_keys!=state_sha(model.K)
        assert sum(x[3]for x in history)==45354 and sum(x[-1]for x in history)==4608
        m.phase='readout';m.progress(m.rows)
        active=evaluate(model)
        report['arms'][arm]=dict(updates=len(history),trainable=sum(t.numel()for t in model.parameters()if t.requires_grad),active=active,
            mean_losses=[np.mean(history[i:i+42],axis=0).tolist()for i in range(0,252,42)])
    assert m.step==504 and m.rows==34440 and m.calls['infer']==530 and m.calls['train']==1512
    assert state_sha([K,V,h,h2,table])==before
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats,frozen=before)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v890_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v890_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
