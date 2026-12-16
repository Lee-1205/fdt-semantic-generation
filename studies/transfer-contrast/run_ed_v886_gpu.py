"""V886. Frozen decoder mixing and central site transfer. No gold syntax at inference."""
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
os.environ['OPENBLAS_NUM_THREADS']='1'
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
        self.stop=(P/'research/artifacts/ed_v886_dec16/cpu_preflight_owned/STOP') if pre else self.out/'STOP'
        self.limit=180 if pre else 8596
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
            if owned_output_bytes(self.out)>200*2**20:raise OSError('artifact cap')
            io.atomic_json(self.out/'progress.json',dict(memory=watch.stats,rows=i,calls=self.calls,updates=getattr(self,'step',0),phase=getattr(self,'phase','initial'),time=time.time(),pid=os.getpid()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--preflight',action='store_true')
    a=ap.parse_args();p=io.load_json(a.plan);out=a.output.resolve();pre=a.preflight
    if not __debug__:raise ValueError('asserts required')
    assert p['schema']=='ed_v886_raw' and p['device']=='cuda' and Path(p['output'])==out==P/'runs/ed_v886_dec16'
    assert p['authorized']==(not pre) and p['max_attempts']==0 and p['train_rows']==0 and p['solve_cap']==0
    assert p['max_calls']==8596 and p['upper_calls']==8596 and p['wall_seconds']==900 and p['rows']==5293
    assert p['max_output_bytes']==220*2**20 and p['disk_floor_GiB']==102 and p['preflight_max_calls']==180
    if not pre:
        assert p['deadline']-p['start']==900 and p['cutoff']==p['start']+780 and (out/'owner_started.json').exists()
        assert os.environ['FDT_ED_V886_PLAN']==sha(a.plan)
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
    from model_ed_v883 import Sense
    report=dict(plan_SHA=sha(a.plan),calls=m.calls,memory=watch.stats,updates=0,exports={})
    m.phase='load';m.progress(0)
    # Only the frozen decoder and its shared vocabulary are materialized.
    raw=torch.load(p['readout'],map_location='cpu',mmap=True,weights_only=True)
    decoder=torch.nn.Sequential(torch.nn.LayerNorm(384),torch.nn.Linear(384,384),torch.nn.GELU(),torch.nn.Linear(384,128))
    decoder.load_state_dict({k[7:]:v[0]for k,v in raw.items()if k.startswith('decode.')},strict=True)
    decoder=decoder.to(dev).eval().requires_grad_(False)
    table=raw['table'][0].to(dev)
    assert table.shape==(199998,128)and not table.requires_grad
    model=torch.load(p['reader'],map_location='cpu',weights_only=True)
    assert model['arm']=='paired'and model['step']==252
    model=model['model']
    sense=Sense(model['K'],model['V'],'paired')
    sense.load_state_dict(model,strict=True)
    sense=sense.to(dev).requires_grad_(False).eval()
    def digest():
        return state_sha([decoder.state_dict(),table,sense.state_dict()])
    before=digest()
    @torch.no_grad()
    def language(x):
        ids=[];margins=[]
        for batch in x.split(512):
            m.charge('control')
            proj=F.normalize(decoder(batch),dim=-1)
            for part in proj.split(64):
                m.charge('control')
                scores=F.linear(part.bfloat16(),table).float()*44
                assert scores.isfinite().all()
                v,i=scores.topk(2,dim=-1)
                ids.append(scores.argmax(1).cpu())
                margins.append((v[:,0]-v[:,1]).cpu())
                del scores
        return torch.cat(ids).numpy(),torch.cat(margins).numpy()
    def mix(k,idx,mass):
        # M = rho diag(1 / total) rho.T. Work entirely within a row.
        rho=np.zeros((len(k),1024),np.float64)
        rho[np.arange(len(k))[:,None],idx]=mass
        keep=(rho.sum(0)>0)
        rho=rho[:,keep]
        M=(rho/np.maximum(rho.sum(0),1e-6))@rho.T
        assert np.max(abs(M-M.T))<1.e-6 and np.max(M.sum(1))<1.00001
        def unwind(A):
            y=k.astype(np.float64)
            for _ in range(3):
                y=k+.70*(y-A@y)
            return y
        wrong=np.roll(M,(1,1),axis=(0,1))
        return unwind(M),unwind(wrong),M@k,np.diag(M),np.argmax(M-np.eye(len(k)),axis=1)
    archive={}
    with torch.no_grad():
        for tag,path,n,expected in zip(('web','long'),p['sources'],[3341,1952],[61223,75920]):
            m.phase=tag;m.progress(m.rows)
            zz=np.load(path,allow_pickle=False)
            off=zz['offsets'];ix=zz['ix'];wt=zz['wt']
            packet=zz['packet' if tag=='web' else 'full']
            assert len(packet)==expected==off[-1] and len(off)==n+1
            if pre:
                short=int(np.argmax(np.diff(off)))
                off=off[short:short+2]
            modes=[[],[],[]];selfs=[];peer=[]
            for j,(l,r)in enumerate(zip(off[:-1],off[1:])):
                if j%32==0:m.check()
                k=packet[l:r,128:]
                a1,a2,a3,d,e=mix(k,ix[l:r],wt[l:r])
                if pre:assert np.array_equal(a1,mix(k,ix[l:r],wt[l:r])[0])
                for arr,u in zip(modes,[a1,a2,a3]):arr.append(u.astype(np.float32))
                selfs.append(d);peer.append(l+e)
            archive[tag+'_self']=np.concatenate(selfs)
            archive[tag+'_peer']=np.concatenate(peer)
            def read(tag0,h0):
                assert np.isfinite(h0).all()
                x=torch.from_numpy(h0).to(dev)
                r,s=language(x)
                if pre:assert np.array_equal(r,language(x)[0])
                archive[tag+'_'+tag0]=r
                archive[tag+'_'+tag0+'_margin']=s
            if tag=='long':read('unscoped',packet[off[0]:off[-1]])
            for name,u in zip(['correct','rotated','mix'],modes):
                x=packet[off[0]:off[-1]].copy()
                x[:,128:]=np.concatenate(u,axis=0)
                read(name,x)
            m.rows+=len(off)-1
            if tag!='web' or pre:continue
            # Offline concept probes only. Positions are pre-registered measurement sites.
            sel=io.load_json(p['select'])[2763:2827]
            assert [i for i,j in sel]==list(range(2872,2936))
            a0=off[2872:2936]
            lengths=off[2873:2937]-a0
            j=np.array([j for i,j in sel])
            assert np.all(j<lengths)
            pos=torch.arange(64,device=dev)
            j=torch.from_numpy(j).to(dev)
            hit=torch.from_numpy(a0).to(dev)[:,None]+torch.arange(int(lengths.max()),device=dev)[None]
            mask=torch.arange(int(lengths.max()),device=dev)[None]<torch.from_numpy(lengths).to(dev)[:,None]
            h=torch.from_numpy(packet).to(dev)[hit]*mask[:,:,None]
            target=h[pos,j].clone()
            other=target[pos^1]
            # A second intervention rotates to a different surface word, matched gap and sense side.
            for name,donor in [('base',target),('sense',other),('word',target[(pos+4)%64])]:
                for part in (['both']if name=='base'else ['both','prior','context']):
                    m.charge('infer')
                    hx=h.clone()
                    if part!='context':hx[pos,j,:128]=donor[:,:128]
                    if part!='prior':hx[pos,j,128:]=donor[:,128:]
                    result=sense(hx,mask)[0][pos,j]
                    assert result.isfinite().all()
                    key='swap_'+name+'_'+part
                    archive[key+'_class']=result.cpu().numpy()
                    archive[key+'_id']=language(hx[pos,j])[0]
    assert digest()==before
    if pre:
        report.update(read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=torch.cuda.is_initialized())
        print('CPU_PREFLIGHT_REPORT '+json.dumps(report));print('CPU_PREFLIGHT_PASS')
        return
    assert m.rows==5293 and m.calls['infer']==7 and sum(m.calls.values())==8596
    assert all(np.isfinite(x).all()for x in archive.values())
    dest=out/'effects.npz'
    with dest.open('xb')as writer:np.savez(writer,**archive)
    report['exports'][dest.name]=sha(dest)
    assert all(sha(k)==v for k,v in p['files'].items())
    m.phase='terminal';m.progress(m.rows)
    report.update(seconds=time.time()-p['start'],weights=before,rows=m.rows)
    io.atomic_json(out/'result.json',report)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (MemoryStop,MemoryError) as exc:
        # Do not allocate a new checkpoint under pressure. Previous durable states remain valid.
        m=P/('research/artifacts/ed_v886_dec16/cpu_preflight_owned' if '--preflight' in sys.argv else 'runs/ed_v886_dec16')
        with (m/'memory_stop.json').open('x')as f:json.dump(dict(failure=repr(exc),memory=watch.stats),f)
        raise
