"""V796. Read-only frozen fuzzy membership extraction. No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v796_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 2200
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
    assert p['schema']=='ed_v796_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v796_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==0 and p['train_rows']==12544 and p['solve_cap']==0
    assert p['max_calls']==2200 and p['upper_calls']==2200 and p['wall_seconds']==900 and p['rows']==3984
    assert p['max_output_bytes']==300*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V796_PLAN']==sha(a.plan)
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
        early=torch.load(source.parent/'full_0001'/'layer_00.pt',map_location='cpu',weights_only=True,mmap=True)
        K,V=net.anchors,net.prior
        K0=early['anchors'][0].to(dev);V0=early['prior'][0].to(dev)
        shuffled=V.roll(313,0)
        K2=torch.randn_like(K);V2=torch.randn_like(V)
        cache={}
        def stash(key):
            def fn(mod,args,value):cache[key]=value
            return fn
        net.bind.register_forward_hook(stash('bind'))
        net.context.register_forward_hook(stash('context'))
        keys=['checked','key1','value1','both1','random_pair','permute_values','self_value','off_diagonal','random_key']
        nrows=3984 if not pre else 2
        output={k:[None]*nrows for k in keys}
        lengths=lens['challenge']
        earlier=io.load_json(source.parent/'fit.json')
        groups=list(pieces(sorted(range(nrows),key=lengths.__getitem__),lengths))
        for group,n in groups:
            idx=torch.from_numpy(data['challenge'][group,:n]).long().to(dev)
            mask=idx>=0;ids=idx.clamp_min(0)
            m.charge('infer')
            kp,kc,ix,w=net.encode(ids,mask)
            q,v=cache['bind'].chunk(2,-1)
            query=F.normalize(q+F.embedding(ids,net.table).float()*11,dim=-1)
            value=torch.cat([v,cache['context']],-1)
            def route(a):
                top,ix=(query@F.normalize(a,dim=-1).T).topk(8,dim=-1)
                rho=q.new_zeros(len(group),n,1024).scatter_(-1,ix,(18*top).softmax(-1)*mask.unsqueeze(-1))
                den=rho.sum(1).unsqueeze(-1).clamp_min(1e-6)
                return rho,rho@((rho.transpose(1,2)@value)/den),(rho.square()/den.transpose(1,2)).sum(-1,keepdim=True)
            mu,c,diag=route(K);mu0,c0,_=route(K0);mu2,c2,_=route(K2)
            assert torch.equal(mu@V,kp) and torch.equal(c,kc)
            off=(kc-diag*value)/(1.-diag).clamp_min(1e-5)
            for name,(a,b) in zip(keys,[(kp,kc),(mu0@V,c0),(mu@V0,kc),(mu0@V0,c0),(mu2@V2,c2),(mu@shuffled,c),(kp,value),(kp,off),(mu2@V,c2)],strict=True):
                m.charge('control')
                z,h,r,t=net.read(a,b,mask)
                assert all(q.isfinite().all()for q in (z,h,r,t))
                if pre:continue
                pred=torch.cat([net.logits(p).argmax(-1) for p in z.flatten(0,1).split(32)]).view_as(ids)
                batch=torch.stack([pred,h.argmax(-1),r.argmax(-1),t.argmax(-1)],-1).tolist()
                for j,i in enumerate(group):output[name][i]=batch[j][:lengths[i]]
        assert before==[state_sha(t) for t in net.parameters()]
        if pre:
            report.update(read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized())
            print('CPU_PREFLIGHT_REPORT '+json.dumps(report));print('CPU_PREFLIGHT_PASS')
            return
        assert output['checked']==earlier and len(groups)==134
        for name,items in output.items():
            f=out/(name+'.json')
            with f.open('x')as writer:json.dump(items,writer,separators=(',',':'))
            report['exports'][name]=sha(f)
        assert all(sha(k)==v for k,v in p['files'].items())
        m.phase='terminal';m.progress(3984)
        report.update(seconds=time.time()-p['start'],weights=state_sha(before),all_normal_equal=True)
        io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v796_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v796_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
