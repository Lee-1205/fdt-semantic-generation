"""V837. Supervised word categories on frozen context. No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v837_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 1337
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
    assert p['schema']=='ed_v837_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v837_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==320 and p['train_rows']==2436 and p['solve_cap']==0
    assert p['max_calls']==1337 and p['upper_calls']==1337 and p['wall_seconds']==900 and p['rows']==5118
    assert p['max_output_bytes']==300*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V837_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==20480 and p['epochs']==16 and p['seed']==1623
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1623);random.seed(1623);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[160,320]
    for f,h in p['files'].items():assert sha(f)==h,f
    from model_ed_v784 import pieces
    from model_ed_v784 import Codec
    import gc
    from shard_ed_v747 import chunks
    assert p['exact']==p['gold_condition']==False and p['token_cap']==3360
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.125)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    from model_ed_v830 import Language,make_order,vocabulary,pair_gap
    assert p['variants']==['margin'] and p['keep']==[160,320] and p['batch']==64
    np.random.seed(1623)
    base=io.load_json(p['input'])
    authored=io.load_json(p['author'])
    joint=io.load_json(p['joint'])
    new=io.load_json(p['edited']);loc=io.load_json(p['replace'])
    assert len(new)==len(loc)==24 and len(set(loc))==24
    contrast=io.load_json(p['contrast'])
    newz=np.load(p['edited_f'])
    cz=np.load(p['contrast_f'])
    for i,t in zip(loc,new):
        assert 64<=i<128 and len(t)==len(authored[i])
        assert sum(a!=b for a,b in zip(t,authored[i]))==1
        authored[i]=t
    rows=base+authored+joint+contrast
    R=len(base);J=R+len(authored)
    assert (R,J,len(rows))==(3738,4778,5118)
    lengths=list(map(len,rows))
    offsets=torch.tensor([0]+lengths).cumsum(0)
    z=np.load(p['features'])
    az=np.load(p['auth_features'])
    frozen_d=az['dcode']
    jz=np.load(p['joint_features'])
    on=az['offsets'];src=newz['offsets']
    ah=az['h'];packet=az['packet']
    for pos,i in enumerate(loc):
        sl=slice(on[i],on[i+1]);other=slice(src[pos],src[pos+1])
        ah[sl]=newz['h'][other]
        frozen_d[sl]=newz['dcode'][other]
        packet[sl]=newz['packet'][other]
    h=torch.from_numpy(np.concatenate([z['h'],ah,jz['h'],cz['h']])).to(dev)
    assert h.shape==(90701,1536) and h.isfinite().all()and max(lengths)==285
    for u,i0,n in [(z,0,R),(az,R,J-R),(jz,J,128),(cz,J+128,212)]:
        assert np.array_equal(u['offsets'],(offsets[i0:i0+n+1]-offsets[i0]).numpy())
    with torch.no_grad():
        table=torch.load(p['base'],weights_only=True,mmap=True,map_location='cpu')['table'][0].to(dev)
        ids=torch.tensor([t for row in rows for t in row],dtype=torch.long,device=dev)
        assert not table.requires_grad and len(ids)==len(h)and table.shape==(199998,128)
        h=torch.cat((h,table[ids].to(dtype=h.dtype)),dim=-1)
        del ids
    K,V=[torch.from_numpy(z[name])for name in ('anchors','prior')]
    seedstate=torch.load(p['parent'],weights_only=True,map_location='cpu')['model']
    parent_sha=state_sha(seedstate)
    extra=io.load_json(p['extra'])
    order,flip=make_order(extra)
    answer=extra['train']
    assert len(answer)==640 and len(order)==320 and len(flip)==160
    assert all(sorted(j for b in order[e:e+20]for j in b['pair'])==list(range(320))for e in range(0,320,20))
    labels=io.load_json(p['train'])
    gold=torch.full((2436,105),-1,dtype=torch.long)
    for i,j,y in labels:
        assert gold[i,j]<0 and j<lengths[i]
        gold[i,j]=y
    for b in order:
        assert all(0<=i<2436 for i in b['plain'])
        for (i,j,y),(k,l,u)in b['web']:
            assert gold[i,j]==y and gold[k,l]==u and i!=k and y!=u and rows[i][j]==rows[k][l]
    def padded(gg):
        n=max(lengths[i]for i in gg)
        assert n*len(gg)<=3360
        starts=offsets[gg,None]
        k=torch.arange(n)[None,:]
        mask=k<torch.tensor([lengths[i]for i in gg])[:,None]
        return h[(starts+k).masked_fill(~mask,0).to(dev)],mask.to(dev)
    def make(arm):
        torch.manual_seed(830)
        model=Language(K,V,arm,seedstate).to(dev)
        assert state_sha({k:t for k,t in model.state_dict().items()if k in seedstate})==parent_sha
        opt=torch.optim.AdamW([dict(params=[v for n,v in model.named_parameters()if not n.startswith(('word.','edit.'))],lr=.00018),
                          dict(params=[*model.word.parameters(),*model.edit.parameters()],lr=.0018)],weight_decay=.01,foreach=False)
        assert {id(t)for g in opt.param_groups for t in g['params']}=={id(t)for t in model.parameters()if t.requires_grad}
        return model,opt
    def step(model,opt,b):
        task=order[b]
        web=[t for pair in task['web']for t in pair]
        g=[t[0]for t in web]+task['plain']
        x,mask=padded(g)
        y=gold[g,:mask.size(1)].to(dev)
        model.train()
        for pg,lr in zip(opt.param_groups,[.00018,.0018]):
            pg['lr']=lr*(.2+.8*math.cos(b/320*math.pi/2)**2)
        m.charge('probe'if pre else 'train')
        pred,*_=model(x,mask)
        arow=torch.arange(len(web),device=dev)
        jj=torch.tensor([t[1]for t in web],device=dev)
        main=F.cross_entropy(pred.flatten(0,1),y.flatten(),ignore_index=-1)
        gap=pair_gap(pred[arow,jj],y[arow,jj])
        mult=0. if model.arm in ('lexical','matched') else .4
        (main+mult*gap).backward()
        sl=[2*k+j for k in task['pair']for j in (0,1)]
        xx,mm=padded([R+i for i in sl])
        rr=torch.arange(32,device=dev)
        where=torch.tensor([answer[i][0]for i in sl],device=dev)
        target=torch.tensor([answer[i^int(model.arm=='scrambled'and i//2 in flip)][1]for i in sl],device=dev)
        m.charge('probe'if pre else 'train')
        _,change,code,*_=model(xx,mm)
        loc=torch.zeros_like(mm);loc[rr,where]=True
        gate=.5*(F.softplus(-change[loc]).mean()+F.softplus(change[mm&~loc]).mean())
        m.charge('probe'if pre else 'train')
        logits=vocabulary(code[rr,where],table)
        ce=F.cross_entropy(logits,target)
        alt=pair_gap(logits,target)
        val=ce+1.5*gate+mult*alt
        assert bool(torch.isfinite(val+main+gap)) and float(val.detach())<64
        val.backward()
        assert all(t.requires_grad==(t.grad is not None)for t in model.parameters())
        if b==0:
            assert model.K.grad.norm()>0 and model.V.grad.norm()>0 and model.word[1].weight.grad.norm()>0
            if model.arm!='lexical':assert model.att.weight.grad.norm()>0
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        assert norm>0
        opt.step();opt.zero_grad(set_to_none=True)
        return [float(ce.detach()),float(main.detach()),float(norm),int((y>=0).sum()),float(gap.detach()),float(gate.detach()),float(alt.detach())]
    def snapshot(model,opt,history):
        rng=np.random.get_state()
        return dict(plan=sha(a.plan),base=p['control'],features=p['files'][p['features']],arm=model.arm,
            step=len(history),cursor=len(history),epoch=len(history)//20,order=order,
            answers=sum(t[3]for t in history),rows=64*len(history),permutation=flip,
            model=model.state_dict(),optimizer=opt.state_dict(),scaler=None,accum=0,history=history,
            cpu=torch.get_rng_state(),gpu=None if pre else torch.cuda.get_rng_state(),python=random.getstate(),
            numpy=[rng[0],rng[1].tolist(),*rng[2:]],calls=m.calls,phase='after_update',completed=m.step)
    def restore(s):
        assert s['plan']==sha(a.plan) and s['order']==order and s['permutation']==flip and s['cursor']==len(s['history'])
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
        print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,temporary_steps=3,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized(),calls=m.calls)))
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
        # Select web locations only after computing logits everywhere.
        sel=io.load_json(p['select'])
        report_arrays={}
        def choose(z):
            ids=[]
            for part in z.split(128):
                m.charge('control')
                logits=vocabulary(part,table)
                assert torch.isfinite(logits).all()
                ids.append(logits.argmax(1))
            return torch.cat(ids).cpu().numpy().astype(np.int32)
        head=np.load(p['head'])
        def allow(a):
            v=a.astype(float)
            return ((v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)@head['frozen'])**2).sum(1)>=head['frozen_cut']
        for name,range_,cap in [('web',list(range(2436,2872)),1024),('joint',list(range(J,J+128)),1024),('word',list(range(R,J)),1024)]:
            n0=offsets[range_[0]].item()
            nt=offsets[range_[-1]+1].item()-n0
            vals=np.zeros((nt,40),np.float32)
            if name=='word':
                pred=np.zeros((nt,),np.int32)
                strength=np.zeros((nt,),np.float32)
                cache=np.zeros((nt,256),np.float32)
                membership=np.zeros((nt,8),np.int16)
                weights=np.zeros((nt,8),np.float32)
            for group,n in pieces(sorted(range_,key=lengths.__getitem__),lengths,cap=cap):
                x,mask=padded(group)
                m.charge('infer')
                logits,gate,code,zz,kp,kc,ix,wt=model(x,mask)
                dest=np.concatenate([np.arange(int(offsets[j])-n0,int(offsets[j+1])-n0)for j in group])
                vals[dest]=logits[mask].cpu().numpy()
                if name=='word':
                    # Select the lexical stream using only the learned gate.
                    cache[dest]=torch.cat([kp,kc],-1)[mask].cpu().numpy()
                    membership[dest]=ix[mask].cpu().numpy()
                    weights[dest]=wt[mask].cpu().numpy()
                    strength[dest]=gate[mask].cpu().numpy()
                    fixed=torch.from_numpy(frozen_d[dest]).to(dev)
                    pred[dest]=choose(torch.where((gate[mask]>0)[:,None],code[mask],fixed))
            if name=='web':report_arrays[name]=vals[[int(offsets[i])-n0+j for i,j,k,t in sel[:1118]]]
            elif name=='joint':report_arrays[name]=vals
            else:
                report_arrays.update(pred=pred,gate=strength,packet=cache,ix=membership,wt=weights)
                assert np.allclose(weights.sum(1),1,atol=1e-6)
                # Swap aligned positions of two matched inputs. Exact alignment from left
                # only, no focus, offset, sense label or alternate word provided.
                starts=az['offsets'];begin=starts[640];end=starts[880]
                reference=torch.from_numpy(cache[begin:end]).to(dev)
                fixed=torch.from_numpy(frozen_d[begin:end]).to(dev)
                peer=np.concatenate([np.arange(starts[i^1],starts[i^1]+lengths[R+i]).clip(max=starts[(i^1)+1]-1)for i in range(640,880)])
                donor=torch.from_numpy(cache[peer]).to(dev)
                for mode in ['swap','swap_kp','swap_kc']:
                    k1,c1=reference.chunk(2,-1);k2,c2=donor.chunk(2,-1)
                    m.charge('infer')
                    _,gate,word,_=model.readout(k1 if mode=='swap_kc'else k2,c1 if mode=='swap_kp'else c2)
                    report_arrays[mode]=choose(torch.where((gate>0)[:,None],word,fixed))
        allow_extra=allow(cz['packet'])
        alt=np.empty((1908,128),np.float32);gate2=np.zeros(1908,np.float32)
        act=np.empty((1908,256),np.float32)
        for group,n in pieces(sorted(range(J+128,len(rows)),key=lengths.__getitem__),lengths,cap=1024):
            x,mask=padded(group)
            m.charge('infer')
            _,gate,code,_,kp,kc,_,_=model(x,mask)
            dest=np.concatenate([np.arange(int(offsets[j]-offsets[J+128]),int(offsets[j+1]-offsets[J+128]))for j in group])
            gate2[dest]=gate[mask].cpu().numpy()
            alt[dest]=code[mask].cpu().numpy()
            act[dest]=torch.cat((kp,kc),-1)[mask].cpu().numpy()
        ok=allow_extra&(gate2>0)
        cand=choose(torch.from_numpy(alt).to(dev))
        report_arrays.update(challenge_ok=ok,challenge_gate=gate2,challenge_alt=cand,challenge_pred=np.where(ok,cand,cz['base']),challenge_act=act,allow=allow(packet))
        assert all(np.isfinite(t).all()for t in report_arrays.values())
        f=out/(model.arm+'_'+str(stepnum)+'.npz')
        with f.open('xb')as fd:np.savez(fd,**report_arrays)
        report['exports'][f.name]=sha(f)
    for arm in p['variants']:
        m.phase='training';m.progress(m.rows)
        model,opt=make(arm)
        history=[];start_keys=state_sha(model.K)
        for b in range(len(order)):
            if (out/'STOP').exists():
                save(model,opt,history,'_stop')
                raise InterruptedError('stop after clean boundary')
            history.append(step(model,opt,b));m.step+=1;m.rows+=64
            if b+1 in p['keep']:
                model,opt=save(model,opt,history)
                assert start_keys!=state_sha(model.K)
                m.phase='readout';m.progress(m.rows)
                if b+1==320:evaluate(model,b+1)
                m.phase='training'
        assert len(history)==320 and state_sha(seedstate)==parent_sha
        report['arms'][arm]=dict(updates=len(history),trainable=sum(t.numel()for t in model.parameters()if t.requires_grad),
            means=np.asarray(history).reshape(16,20,7).mean(1).tolist())
    assert m.step==320 and m.rows==20480 and m.calls==dict(infer=56,train=960,control=321,probe=0)
    assert all(sha(f)==s for f,s in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],updates=m.step,rows=m.rows,memory=watch.stats)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v837_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v837_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
