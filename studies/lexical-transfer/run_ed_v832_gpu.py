"""V832. Read-only control for off-target edits (no prompt, raw text, or edit indices). No gold syntax at inference."""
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
        self.stop=(P/'research/artifacts/ed_v832_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=2 if pre else 237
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
    assert p['schema']=='ed_v832_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v832_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==0 and p['train_rows']==0 and p['solve_cap']==0
    assert p['max_calls']==237 and p['upper_calls']==237 and p['wall_seconds']==900 and p['rows']==30291
    assert p['max_output_bytes']==300*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==2
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V832_PLAN']==sha(a.plan)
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
    assert p['exact']==p['gold_condition']==False and p['token_cap']==128
    dev='cpu' if pre else 'cuda'
    if not pre:
        assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>=12*2**30
        torch.cuda.set_per_process_memory_fraction(.125)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    report=dict(plan_SHA=sha(a.plan),calls=m.calls,memory=watch.stats,updates=0,exports={})
    with torch.inference_mode(),np.load(p['feats'])as f,np.load(p['head'])as head,np.load(p['scores'])as z:
        m.phase='readout';m.progress(0)
        table=torch.load(p['base'],weights_only=True,mmap=True,map_location='cpu')['table'][0].to(dev)
        before=state_sha(table)
        assert not table.requires_grad and table.shape==(199998,128)
        D=f['dcode'];assert D.shape==(30291,128)
        N=128 if pre else len(D)
        frozen=np.empty(N,np.int64)
        def project(x,key):
            V=head[key]
            assert V.shape==(x.shape[-1],10)and np.isfinite(x).all()
            x=x.astype(float)
            x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            return np.sum((x@V)**2,axis=1)
        def choose(x):
            m.charge('infer')
            logits=(torch.from_numpy(x).to(dev).bfloat16()@table.T).float()*44
            assert torch.isfinite(logits).all()
            return logits.argmax(1).cpu().numpy()
        for b in range(0,N,128):
            m.rows=b
            frozen[b:b+128]=choose(D[b:b+128])
        gate=z['gate'][:N]
        old=z['pred'][:N]
        assert np.array_equal(old[gate<=0],frozen[gate<=0])
        raw=dict(base=frozen)
        for k,x in [('logit',None),('semantic',z['packet']),('frozen',f['packet']),('output',D)]:
            m.check()
            s=gate if x is None else project(x[:N],k)
            keep=(s>=head[k+'_cut'])&(gate>0)
            raw[k+'_scores']=s
            raw[k+'_mask']=keep
            raw[k]=np.where(keep,old,frozen)
            if pre and x is not None:assert np.array_equal(project(x[:N],k),s)
        assert state_sha(table)==before
        if pre:
            assert np.array_equal(choose(D[:128]),frozen)and m.charges==2
            report.update(read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized())
            print('CPU_PREFLIGHT_REPORT '+json.dumps(report));print('CPU_PREFLIGHT_PASS')
            return
        assert m.charges==237 and all(np.isfinite(t).all()for t in raw.values())
        fp=out/'readout.npz'
        with fp.open('xb')as writer:np.savez(writer,**raw)
        report['exports'][fp.name]=sha(fp)
        assert all(sha(k)==v for k,v in p['files'].items())
        m.phase='terminal';m.progress(N)
        report.update(seconds=time.time()-p['start'],rows=N,weights=before)
        io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v832_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v832_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
