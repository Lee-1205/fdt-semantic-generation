"""V872. Read-only frozen fuzzy membership extraction. No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v872_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 1714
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
            if owned_output_bytes(self.out)>500*2**20:raise OSError('artifact cap')
            io.atomic_json(self.out/'progress.json',dict(memory=watch.stats,rows=i,calls=self.calls,updates=getattr(self,'step',0),phase=getattr(self,'phase','initial'),time=time.time(),pid=os.getpid()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--preflight',action='store_true')
    a=ap.parse_args();p=io.load_json(a.plan);out=a.output.resolve();pre=a.preflight
    if not __debug__:raise ValueError('asserts required')
    assert p['schema']=='ed_v872_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v872_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==0 and p['train_rows']==0 and p['solve_cap']==0
    assert p['max_calls']==1714 and p['upper_calls']==1714 and p['wall_seconds']==900 and p['rows']==1952
    assert p['max_output_bytes']==520*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V872_PLAN']==sha(a.plan)
        with (out/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),parent=os.getppid(),time=time.time(),plan=sha(a.plan)),f)
    assert p['memory']==LIMITS and p['total_exposure']==0 and p['epochs']==0 and p['seed']==1623
    m=Budget(p,pre);m.progress(0)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1623);random.seed(1623);torch.use_deterministic_algorithms(True)
    assert p['cpu_cache']==16 and p['keep']==[]
    for f,h in p['files'].items():assert sha(f)==h,f
    from model_ed_v780 import Codec as Base,pieces
    from model_ed_v784 import Codec
    import gc
    from shard_ed_v747 import chunks
    assert p['exact']==p['gold_condition']==False and p['token_cap']==512
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.125)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    data=sum([io.load_json(f)for f in p['sources']],[])
    lens=list(map(len,data))
    assert len(data)==1952 and sum(lens)==75920 and max(lens)==475
    assert sum(lens[:1152])==18240 and sum(lens[-128:])==1920
    report=dict(plan_SHA=sha(a.plan),calls=m.calls,memory=watch.stats,updates=0,exports={})
    stage='784';cls=Codec
    with torch.inference_mode():
        m.phase='load';m.progress(0)
        with torch.device('meta'):net=cls()
        net.to_empty(device=dev)
        source=P/'runs'/('ed_v'+stage+'_dec16')/'full_0392'
        marker=io.load_json(source/'complete.json')
        assert marker['updates']==392 and marker['sha']==p['control'][stage]
        for j,items in chunks(net).items():
            m.check()
            path=source/('layer_%02d.pt'%j)
            part=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
            assert set(part)=={nm for nm,t in items}
            for name,t in items:
                v=part[name][0]
                assert v.shape==t.shape and v.dtype==t.dtype
                t.copy_(v)
            del v,part
        net.requires_grad_(False).eval()
        assert sum(q.numel() for q in net.parameters())==425276430



        before=[state_sha(t) for t in net.parameters()]
        cache={}
        def stash(mod,args,out):
            cache['h']=args[0]
            cache['parts']=out
        net.bind.register_forward_hook(stash)
        m.phase='encode';m.progress(0)
        order=sorted(range(len(data)),key=lens.__getitem__)if not pre else [0,1,lens.index(475),1824]
        offsets=np.cumsum([0]+lens)
        nsum=int(offsets[-1])
        h=np.zeros((nsum,1536),np.float16)
        ix=np.zeros((nsum,8),np.int16)
        wt=np.zeros((nsum,8),np.float32)
        done=0
        packet=np.zeros((nsum,384),np.float32)
        emitted=np.full(nsum,-1,np.int32)
        fullpacket=np.zeros((nsum,384),np.float32)
        # Full document h. Local Kc only through learned readings inside the punctuation segment.
        def scoped(ids,mask,state,ix,wt,h):
            m.charge('control')
            value=torch.cat([net.bind(h)[:,128:],net.context(h)],dim=-1)
            rows=torch.arange(len(ids),device=dev)[:,None].expand_as(mask)[mask]
            punct=((ids==13)|(ids==30)|(ids==0))[mask]
            at=torch.zeros_like(punct)
            at[1:]=punct[:-1]|(rows[1:]!=rows[:-1])
            seg=at.long().cumsum(0)
            w=wt[mask];idx=ix[mask]+seg[:,None]*1024
            # Small segment loop avoids nondeterministic scatter-add.
            cut=[0]+torch.where(at)[0].tolist()+[len(rows)]
            y=torch.empty_like(value)
            for l,r in zip(cut,cut[1:]):
                rho=torch.zeros((r-l,1024),device=dev).scatter_(1,idx[l:r]%1024,w[l:r])
                y[l:r]=rho@((rho.T@value[l:r])/rho.sum(0).clamp_min(1.e-6)[:,None])
            return torch.cat((state[:,:128],y),dim=1)
        for group,n in pieces(order,lens):
            x=torch.tensor([data[j]+[-1]*(n-lens[j])for j in group],device=dev)
            mask=x>=0
            m.charge('infer')
            kp,kc,indices,weights=net.encode(x.clamp_min(0),mask)
            raw=cache['h'][mask]
            if pre:
                m.charge('probe')
                second=net.encode(x.clamp_min(0),mask)
                assert torch.equal(raw,cache['h'][mask])and all(torch.equal(l,r)for l,r in zip(second,(kp,kc,indices,weights)))
            dest=np.concatenate([np.arange(offsets[i],offsets[i+1])for i in group])
            state=torch.cat((kp,kc),-1)[mask]
            fullpacket[dest]=state.cpu().numpy()
            local=scoped(x,mask,state,indices,weights,raw)
            if pre:
                assert torch.equal(local,scoped(x,mask,state,indices,weights,raw))
                assert torch.equal(local[:,:128],state[:,:128])
            packet[dest]=local.cpu().numpy()
            m.charge('control')
            codes=F.normalize(net.decode(local),dim=-1)
            pieces0=[]
            for q in codes.split(64):
                m.charge('control')
                score=net.logits(q)
                assert score.isfinite().all()
                pieces0.append(score.argmax(1))
                del score
            emitted[dest]=torch.cat(pieces0).cpu().numpy()
            h[dest]=raw.cpu().numpy()
            ix[dest]=indices[mask].cpu().numpy()
            wt[dest]=weights[mask].cpu().numpy()
            done+=len(group);m.rows=done
        store=dict(packet=packet,full=fullpacket,emitted=emitted,h=h,ix=ix,wt=wt,offsets=offsets,anchors=net.anchors.float().cpu().numpy(),prior=net.prior.float().cpu().numpy())
        assert before==[state_sha(t) for t in net.parameters()]
        if pre:
            report.update(read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized())
            print('CPU_PREFLIGHT_REPORT '+json.dumps(report));print('CPU_PREFLIGHT_PASS')
            return
        assert done==1952 and emitted.min()>=0 and m.calls["infer"]==156 and sum(m.calls.values())==1714 and np.allclose(wt.sum(1),1,atol=1e-5) and all(np.isfinite(t).all()for t in store.values())
        f=out/'features.npz'
        with f.open('xb')as writer:np.savez(writer,**store)
        report['exports'][f.name]=sha(f)
        assert all(sha(k)==v for k,v in p['files'].items())
        m.phase='terminal';m.progress(done)
        report.update(seconds=time.time()-p['start'],weights=state_sha(before),rows=done,skip_usage=0)
        io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v872_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v872_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
