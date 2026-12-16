"""V861. Closed form within-word sense contrasts using only fuzzy memory at inference."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from collections import Counter,defaultdict
import itertools
read=lambda f:json.loads(Path(f).read_bytes())
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
ctx=[np.load(a(858)/(tag+'.npz'),allow_pickle=False)for tag in ['normal','paired']]
offsets=[z['offsets']for z in ctx]
end=offsets[0][2436]
boundary=offsets[0][-1]
off=np.concatenate([offsets[0],offsets[1][1:]+boundary])
assert end==44560 and boundary==51094 and off[-1]==57758
def data(k):return torch.from_numpy(np.concatenate([z[k]for z in ctx]))
kp,kc,peer,base=[data(k)for k in ['kp','kc','peer','ref']]
T=read(a(817)/'train.json')
assert len(T)==9204 and all(i<2436 and j<off[i+1]-off[i] and 0<=y<40 for i,j,y in T)
positions=torch.tensor([off[i]+j for i,j,_ in T])
assert len(set(positions.tolist()))==9204 and int(positions.max())<end
Y=F.one_hot(torch.tensor([y for _,_,y in T]),num_classes=40).double()
guard()
# Fuzzy local reads, same anchor value space and sentence reset. No token ID or label input.
def unit(x):return F.normalize(x,dim=-1)
z=unit(kp+kc)
def directional(z,off):
    M=torch.arange(len(z))
    sentence=torch.repeat_interleave(torch.arange(len(off)-1),torch.tensor(np.diff(off)))
    def move(k):
        j=(M+k).clamp(0,len(z)-1)
        return z[j]*((sentence[M]==sentence[j])&(M+k==j))[:,None]
    out=[]
    for side in (-1,1):
        near=move(side)
        far=unit(sum(move(side*i)/i for i in [2,3,4,5]))
        out.extend([near,far])
    return torch.cat(out,1)
b=directional(z,off)
# Check batch isolation, both directions, exact CPU replay.
for j in [0,2435,2436,3047,3048,3175]:
    l,r=off[j:j+2]
    assert torch.equal(directional(z[l:r],[0,r-l]),b[l:r])
guard()
# TRAIN metadata selects sense pairs for fitting, never used for inference.
metadata=read(a(817)/'gold.json')
byword=defaultdict(list)
for i,r in enumerate(metadata['rows'][:2436]):
    for u,v,t,l,y in r['hits']:
        byword[tuple(r['ids'][u:v+1])].append((int(off[i]+v),metadata['classes'].index(y),r['doc']))
assert sum(map(len,byword.values()))==9204
# Balance contrasting senses and within each sense keep the first instance per document.
left=[];right=[];types=0
for key,occ in byword.items():
    senses=defaultdict(dict)
    for pos,label,doc in occ:senses[label].setdefault(doc,pos)
    used=False
    for l,r in itertools.combinations(sorted(senses),2):
        ldoc,rdoc=senses[l],senses[r]
        valid=[(ldoc[x],rdoc[y])for x in ldoc for y in rdoc if x!=y]
        if not valid:continue
        used=True
        picks=np.linspace(0,len(valid)-1,min(6,len(valid)),dtype=int)
        for j in picks:
            p0,p1=valid[j]
            left.append((p0,l));right.append((p1,r))
    types+=int(used)
assert types==473 and len(left)==len(right)<8000
p0,l0=torch.tensor(left).T;p1,l1=torch.tensor(right).T
assert int(torch.cat([p0,p1]).max())<end and (l0!=l1).all()
delta=(F.one_hot(l0,40)-F.one_hot(l1,40)).double()
def ridge(x,y):
    global count
    guard()
    count+=1
    assert count<=4 and x.size(0)==len(left)
    m=x.double()
    gram=m.T@m;gram.diagonal().add_(2.)
    return torch.linalg.solve(gram,m.T@y).float()
count=0
X=b[p0]-b[p1]
z0=z[p0]-z[p1]
Z=torch.cat([z0,X*.5],1)
gen=torch.Generator().manual_seed(861)
params={'context':ridge(X,delta),'joint':ridge(Z,delta),
        'sham':ridge(X,delta*(2*torch.randint(2,(len(X),1),generator=gen)-1)),
        'lexical':ridge(z0,delta)}
assert count==4
# A global additive correction. No candidate sets or per-word dictionary.
# Fit an intercept on the training observations so corrections average to zero per logit.
means={'context':b[positions].mean(0),'lexical':z[positions].mean(0)}
def infer(scores,z,b,maps,means):
    tc=b-means['context']
    tz=z-means['lexical']
    joint=torch.cat([tz,tc*.5],1)
    # Scale a unit pairwise difference to four logit units. A second scale is diagnostic only.
    correction=tc@maps['context']
    return {'V821':scores,'context':scores+4*correction,'half':scores+2*correction,
        'sham':scores+4*tc@maps['sham'],'joint':scores+4*joint@maps['joint'],
        'lexical':scores+4*tz@maps['lexical'],
        'mirror':scores+4*(b.roll(256,1)-means['context'])@maps['context']}
outputs=infer(base[end:],z[end:],b[end:],params,means)
for k,p in outputs.items():assert p.isfinite().all()and p.shape==(13198,40)
guard()
g=read(a(817)/'gold.json')
classes=g['classes']
hits=[];gt=[];traincheck=[];seen=set()
for i,row in enumerate(g['rows']):
    for u,v,word,l,y in row['hits']:
        if i<2436:
            traincheck.append([i,v,classes.index(y)]);seen.add(l)
        else:
            hits.append([off[i]+v-end,row['doc'],word,l,tuple(row['ids'][u:v+1]),y])
            gt.append(classes.index(y)if y in classes else -1)
assert traincheck==T and len(hits)==1294
Yd=np.array(gt)
ix=np.array([h[0]for h in hits])
new=np.array([i for i,h in enumerate(hits[:1118])if h[3]not in seen])
groups=defaultdict(list)
for i,h in enumerate(hits[:1118]):groups[(h[4],h[5][0])].append(i)
pairs=[]
for seq in groups.values():
    for i,k in itertools.combinations(seq,2):
        if Yd[i]!=Yd[k] and hits[i][1]!=hits[k][1]:
            pairs.append((i,k));break
assert len(pairs)==47 and len(new)==152
dual=read(a(823)/'labels.json')
loc=np.array([[off[i+3048]+j-end for j in row[5]]for i,row in enumerate(dual)])
truth=np.array([[classes.index(tag)for tag in row[6]]for row in dual])
assert loc.shape==truth.shape==(128,2)and np.array_equal(truth[0::2],truth[1::2,::-1])
assert all(u[1:4]==v[1:4] and u[4]==0 and v[4]==1 for u,v in zip(dual[::2],dual[1::2]))
own=data('own').numpy().flatten()[end:]
others=data('support').numpy().flatten()[end:]
def inspect(ix):
    return dict(n=int(ix.size),mean=float(own[ix].mean()),median=float(np.median(own[ix])),no_peer=int((others[ix]==0).sum()))
metrics=dict(web=inspect(ix[:1118]),dual=inspect(loc),conditions={})
old=np.load('runs/ed_v821_dec16/balanced_510.npz')['pred'][:1294]
dualold=np.load('runs/ed_v824_dec16/features.npz')['balanced']
assert np.array_equal(old.argmax(1),outputs['V821'][ix].argmax(1).numpy())
assert np.array_equal(dualold.argmax(1),outputs['V821'][-6664:].argmax(1).numpy())
metrics['max_diff']=[float(np.abs(old-outputs['V821'][ix].numpy()).max()),float(np.abs(dualold-outputs['V821'][-6664:].numpy()).max())]
for tag,p in outputs.items():
    v=p.argmax(1).numpy(); c=v[ix]==Yd
    ok=(v[loc]==truth).all(1)
    both=ok.reshape(-1,2).all(1)
    metrics['conditions'][tag]=dict(web=int(c[:1118].sum()),unseen=int(c[new].sum()),
        pairs=int(c[np.array(pairs)].all(1).sum()),authored=int(c[1118:1166].sum()),
        same_row=int(ok.sum()),both_orders=int(both.sum()),short=int(both[::2].sum()),long=int(both[1::2].sum()),
        byword={dual[i][1]:int(both[i//2:i//2+8].sum())for i in range(0,128,16)})
guard()
assert not torch.cuda.is_initialized()
metrics.update(types=types,contrasts=len(left),solves=count)
with (root/'aggregate.json').open('x')as f:json.dump(metrics,f,indent=1)
with (root/'logits.npz').open('xb')as f:np.savez(f,**{k:v.numpy()for k,v in outputs.items()})
with (root/'maps.pt').open('xb')as f:torch.save(dict(maps=params,means=means,left=left,right=right),f)
saved=torch.load(root/'maps.pt',map_location='cpu',weights_only=True)
again=infer(base[end:],z[end:],b[end:],saved['maps'],saved['means'])
assert all(torch.equal(v,again[k])for k,v in outputs.items())
assert all(sha(f)==v for f,v in plan['files'].items()) and not torch.cuda.is_initialized()
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,updates=0,solves=count,contrasts=len(left),logits=sha(root/'logits.npz'),maps=sha(root/'maps.pt'),summary=sha(root/'aggregate.json'))))
print('CPU_PREFLIGHT_PASS')
