"""V809. Read-only frozen fuzzy membership extraction. No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v809_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 1600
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
    assert p['schema']=='ed_v809_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v809_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==0 and p['train_rows']==12544 and p['solve_cap']==0
    assert p['max_calls']==1600 and p['upper_calls']==1600 and p['wall_seconds']==900 and p['rows']==25060
    assert p['max_output_bytes']==300*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V809_PLAN']==sha(a.plan)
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
    data={k:np.load(p[k],mmap_mode='r')[:,:,0] for k in ('challenge','train_set')}
    lens={k:(v>=0).sum(1).tolist() for k,v in data.items()}
    assert sum(lens['challenge'])==65842 and sum(lens['train_set'])==449192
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
        assert sum(q.numel() for q in net.parameters())==(425276430 if cls==Codec else 423483584)



        before=[state_sha(t) for t in net.parameters()]
        cache={}
        def stash(mod,args,out):
            cache['h']=args[0]
            cache['parts']=out
        net.bind.register_forward_hook(stash)
        root=P/'research/artifacts/ed_v798_dec16'
        picks=io.load_json(root/'picks.json')
        assert len(picks)==25060
        stim=io.load_json(root/'stim.json')
        assert len(stim)==128 and max(map(len,stim))==12
        data['new']=np.array([row+[-1]*(12-len(row)) for row in stim],np.int32)
        lens['new']=list(map(len,stim))
        # Condition 1. Isolated word representation, unique token once.
        keys=['train_set','challenge','new']
        ids=np.array([data[keys[k]][i,j]for k,i,j in picks])
        unique,inverse=np.unique(ids,return_inverse=True)
        assert len(unique)==5690
        iso=np.empty((len(unique),1536),np.float16)
        m.phase='isolated';m.progress(0)
        for j in range(0,len(unique) if not pre else 4,512):
            x=torch.from_numpy(unique[j:j+(512 if not pre else 4)]).long().to(dev)[:,None]
            m.charge('infer')
            net.encode(x,x>=0)
            iso[j:j+len(x)]=cache['h'][:,0].cpu().numpy()
        # Condition 2. Set just the chosen word vector to zero before the first contextual layer.
        # All other words and relative positions preserved. No labels passed.
        lengths=[lens[keys[k]][i]for k,i,j in picks]
        assert sum(lengths)==730521
        m.phase='zero_word';m.progress(0)
        zero=np.empty((len(ids),1536),np.float16)
        def blank(mod,args):
            t=args[0].clone()
            t[ar,cols,:]=0
            return (t,)
        net.lift.register_forward_pre_hook(blank)
        order=sorted(range(len(ids)),key=lengths.__getitem__)if not pre else [0,21370,24932]
        done=0
        for group,n in pieces(order,lengths):
            seq=np.full((len(group),n),-1,np.int64)
            for g,at in enumerate(group):
                k,i,j=picks[at]
                seq[g,:lengths[at]]=data[keys[k]][i,:lengths[at]]
            x=torch.from_numpy(seq).to(dev)
            ar=torch.arange(len(group),device=dev)
            cols=torch.tensor([picks[g][-1]for g in group],device=dev)
            assert torch.equal(x[ar,cols],torch.from_numpy(ids[group]).to(dev).long())
            m.charge('control')
            net.encode(x.clamp_min(0),x>=0)
            h=cache['h'][ar,cols]
            if pre:
                x[ar,cols]=12
                m.charge('probe')
                net.encode(x.clamp_min(0),x>=0)
                assert torch.equal(h,cache['h'][ar,cols])
            zero[group]=h.cpu().numpy()
            done+=len(group);m.rows=done
        store={'isolated':iso,'inverse':inverse,'ids':ids,'zero':zero}
        assert before==[state_sha(t) for t in net.parameters()]
        if pre:
            report.update(read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized())
            print('CPU_PREFLIGHT_REPORT '+json.dumps(report));print('CPU_PREFLIGHT_PASS')
            return
        assert done==25060 and sum(m.calls.values())==1496 and all(np.isfinite(t).all()for t in store.values())
        f=out/'features.npz'
        with f.open('xb')as writer:np.savez(writer,**store)
        report['exports'][f.name]=sha(f)
        assert all(sha(k)==v for k,v in p['files'].items())
        m.phase='terminal';m.progress(len(picks))
        report.update(seconds=time.time()-p['start'],weights=state_sha(before),rows=len(picks))
        io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v809_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v809_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
