"""V884. Audit all saved checkpoints and construct count baselines. No evaluation labels."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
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
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==410 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from model_ed_v901 import Sets,compile_prior,memberships
from collections import Counter
N=Path('research/artifacts/ed_v900_dec17');D=Path('runs/ed_v901_dec17')
read=lambda p:json.loads(p.read_bytes().decode('utf-8-sig'))
for k in ('LICENSE','SemCor_README'):
    with (root/k).open('xb')as f:f.write((N/k).read_bytes())
assert read(D/'final_status.json')['exit']['all_owned_processes_gone']and not read(D/'root_terminal_native.json')['remaining']
r=read(D/'result.json')
for f,h in r['exports'].items():assert sha(D/f)==h
d=np.load(N/'split.npz')
ids,off,y,ix,wt,par=[torch.from_numpy(d[k]).long()if k!='weight'else torch.from_numpy(d[k])for k in ('ids','offsets','labels','ix','weight','parent')]
n=30894;wds=ids[:len(y)].unique()
keys=read(N/'keys.json');vocab=keys['vocab'];names=keys['names']
addr=torch.zeros(len(wt),dtype=torch.long);addr[wds]=torch.arange(len(wds))+1
cnt=torch.bincount(ids[:len(y)],minlength=len(wt))
q=compile_prior(ix,wt,par)
bank=addr,q,ix,wt,par
# Only scored AFTER export. Replay using entire untagged rows and change one channel at a time.
order=read(N/'train_order.json')
assert sha(N/'train_order.json')=='788fcd03b324cf85293676eb83c6a1982641f7c666bded65f5d1ebc91722a2e0'
for arm in ['plain','seed']:
    guard()
    a=torch.load(D/(arm+'_2308.pt'),map_location='cpu',weights_only=True)
    assert a['cursor']==a['step']==len(a['history'])==2308 and a['order']==order
    assert a['answers']==642784 and a['epoch']==4 and a['rows']==147648 and a['arm']==arm
    assert a['plan']==r['plan_SHA']and a['gpu']is not None and a['cpu']is not None
    model=Sets(len(wds),arm);model.load_state_dict(a['model'],strict=True);model.eval()
    assert len(a['optimizer']['state'])==len(list(model.parameters()))
    assert all(float(t['step'])==2308 and torch.isfinite(t['exp_avg']).all() and torch.isfinite(t['exp_avg_sq']).all()for t in a['optimizer']['state'].values())
    assert set(sum(a['ownership'],[]))==set(a['model'])
    assert all(torch.isfinite(t).all()for t in model.parameters())
    assert np.allclose(np.mean(np.array(a['history']).reshape(4,577,-1),1),r['arms'][arm]['mean_losses'])
guard()
normal=np.load(D/'seed.npz')
actual=normal['normal'];ref=normal['fine']
results={};calls=0;high=0
lens=off.diff()
for mode,bank0 in [('replay',bank),('no_detail',(addr,q,ix,wt*0,par)),('no_style',bank)]:
    outputs=[];fine=[]
    for i in range(n,len(lens),64):
        guard()
        sizes=lens[i:i+64]
        p=torch.arange(int(sizes.max()))[None,:];mask=p<sizes[:,None]
        wr=ids[(off[i:i+len(sizes),None]+p).masked_fill(~mask,0)].masked_fill(~mask,0)
        if mode=='no_style'and i==n:model.style.weight.zero_()
        calls+=1;assert calls<=plan['max_calls']
        result=model(wr,mask,bank0)
        outputs.append(result[0][mask].numpy())
        if mode=='replay':fine.append(memberships(result)[1][mask].numpy())
    z=np.concatenate(outputs)
    if mode=='replay':
        high=float(np.max(np.abs(z-actual)))
        print("replay",high,np.max(np.abs(np.concatenate(fine)-ref)),flush=True)
        assert high<.001 and np.max(np.abs(np.concatenate(fine)-ref))<.0001
    else:results[mode]=z
model.load_state_dict(a['model'])
guard()
# Invert each trained membership, including the root fallback, with no labels.
# Membership over TRAIN spellings only. Save full activation for individual terms.
out=[];fine=[];coarse=[]
for x in wds.split(2048):
    guard()
    calls+=1;assert calls<=plan['max_calls']
    z=model(x[:,None],torch.ones(len(x),1,dtype=torch.bool),bank,'zero_context')
    b,f=memberships(z);out.append(z[1][:,0].softmax(-1));fine.append(f[:,0]);coarse.append(b[:,0])
p=torch.cat(out);f=torch.cat(fine);b=torch.cat(coarse)
assert torch.allclose(b.sum(1)+f.sum(1),torch.ones(len(wds)))
assert torch.allclose(p,(model.res[1:]+(1+36*q[wds]).log()).softmax(1))
assert calls==392
results.update(form=wds,root=p,broad=b,fine=f)
with (root/'memory.npz').open('xb')as fp:np.savez(fp,**{k:np.asarray(v)for k,v in results.items()})
# Auditable posting list. Only words actually seen in fit, no held vocabulary.
first=[];mem=ix[wds];weights=f.numpy()
for i in range(40):
    vals=p[:,i].numpy()
    top=np.argsort(-vals)[:12]
    first.append(dict(id=i,title=names[i],above_half=int((vals>=.5).sum()),samples=[[vocab[int(wds[j])],round(float(vals[j]),5),int(cnt[wds[j]])]for j in top]))
assoc=[[]for _ in range(1024)]
for i,j in np.argwhere(weights>0):
    assoc[int(mem[i,j])].append([vocab[int(wds[i])],round(float(weights[i,j]),6),int(cnt[wds[i]])])
for i in range(40,1024):
    top=sorted(assoc[i],key=lambda x:(-x[1],x[0]))
    first.append(dict(id=i,title=names[i],nonzero=len(top),samples=top[:12]))
with (root/'sets.json').open('x')as g:json.dump(first,g)
guard()
assert all(sha(f)==v for f,v in plan['files'].items())
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,gap=high,words=len(p),fine_active=sum(bool(x)for x in assoc[40:]),sets=sha(root/'sets.json'),memory=sha(root/'memory.npz'))))
print('CPU_PREFLIGHT_PASS')
