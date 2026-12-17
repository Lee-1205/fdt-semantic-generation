"""V997. Independent optimizer, order and frozen checkpoint review. Export numeric lexical channels."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==9 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch,random
torch.set_num_threads(2);torch.set_num_interop_threads(1)
from model_ed_v996 import Context
d=Path('runs/ed_v996_dec17')
def get(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
r=get(d/'result.json');fin=get(d/'final_status.json');n=get(d/'root_terminal_native.json')
assert r['plan_SHA']==sha(d/'plan.json')==n['sha'] and fin['status']=='COMPLETE'and fin['exit']['all_owned_processes_gone'] and not n['remaining']and len(n['seen'])==4 and n['ownerExit']==fin['exit_code']==0
assert r['rows']==10193431 and r['updates']==r['calls']['train']==2489 and r['base_updates']==0
A=Path('research/artifacts')
for f,h in get(d/'plan.json')['files'].items():guard();assert sha(f)==h
order=np.load(A/'ed_v995_dec17/order.npz')['order']
freq=np.load(A/'ed_v995_dec17/train.npz')['freq']
q=np.load(A/'ed_v995_dec17/encoding.npz');rev=q['rev'];word=q['word']
z=np.load(A/'ed_v900_dec17/split.npz')
o=z['offsets'];x=z['ids'][o[32229]:];o=o[32229:]-o[32229]
# Deterministic sample from held docs, no WSD labels or forced predicted vocabulary mask.
row=np.repeat(np.arange(len(o)-1),np.diff(o))
at=np.flatnonzero(rev[x]>0)[::7]
def neighbors(x,o,r,at):
    b=np.array([-5,-4,-3,-2,-1,1,2,3,4,5])+at[:,None]
    mask=(b>=o[r[at],None])&(b<o[r[at]+1,None])
    u=x[b.clip(0,len(x)-1)]
    return torch.from_numpy(rev[np.where(mask&(u!=x[at,None]),u,0)].astype('int64'))
at=at[:4096]
assert len(at)==4096 and not rev[0]
y=rev[x[at]]-1
v=neighbors(x,o,row,at)
assert np.all(v.numpy()!=y[:,None]+1)
net=Context()
stats={};calls=0
for step in [0,256,2489]:
    guard()
    if step:
        path=d/('context_%d.pt'%step)
        assert r['exports'][path.name]==sha(path)
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['plan']==n['sha']and state['step']==state['cursor']==state['completed']==state['calls']['train']==step
        assert state['epoch']==step//2489 and np.array_equal(state['order'].numpy(),order)
        assert state['accum']==0 and state['scaler']==None and state['gpu'].dtype==torch.uint8 and len(state['numpy'][1])==624
        assert state['rows']==min(4096*step,len(order))
        assert state['ownership']==[[a for a,b in net.named_parameters()]]
        assert all(int(v0['step'])==step and torch.isfinite(v0['exp_avg']).all() and torch.isfinite(v0['exp_avg_sq']).all()for v0 in state['optimizer']['state'].values())
        assert len(state['optimizer']['state'])==len(list(net.parameters()))
        if step==256:head=state['history']
        else:assert state['history'][:256]==head
        history=np.array(state['history'])
        assert np.isfinite(history).all() and history[:,3].sum()==state['rows']
        net.load_state_dict(state['model'],strict=True)
        assert all(torch.isfinite(t).all()for t in net.parameters())
    else:
        torch.manual_seed(996)
        net=Context()
        with torch.no_grad():
            f=(torch.from_numpy(freq[1:]).float()+1).log()
            net.out.bias.copy_(f-f.mean())
    net.eval()
    with torch.no_grad():
        def evaluate(w):
            global calls
            guard();calls+=1;assert calls<=9
            a=net(w)
            hit=a.argmax(1)
            return dict(hit=int((hit.numpy()==y[:len(w)]).sum()),nll=float(torch.nn.functional.cross_entropy(a,torch.from_numpy(y[:len(w)]).long())))
        k=v[:128]
        # one small independent repeat at final etc
        with torch.no_grad():
            pred=evaluate(v);alt=evaluate(v.roll(17,0));check=evaluate(v);assert check==pred
            stats[step]=[pred,alt,check]
        with (root/('bank%d.npz'%step)).open('xb')as f:
            np.savez(f,context=net.input.weight.numpy(),decoder=net.out.weight.numpy(),gate=net.gate.numpy(),word=word,rev=rev)
assert calls==9
with (root/'audit.json').open('x')as f:json.dump(dict(result=r,statistics=stats,sites=len(y),first_window=list(history[:128].mean(0)),last_window=list(history[-128:].mean(0)),bytes=sum(t.stat().st_size for t in d.iterdir() if t.is_file())),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
