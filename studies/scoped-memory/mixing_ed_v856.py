"""V856. Isolate scale vs mixing in fuzzy memory and retain frozen inputs for offline tests."""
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
a=p.parse_args()
root=Path(a.output)
plan=json.loads(Path(a.plan).read_bytes())
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==2
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from model_ed_v852 import Binder
from data_ed_v779 import tokenizer
import re,collections
torch.manual_seed(855)
encode=tokenizer().encode_ordinary
read=lambda f:json.loads(Path(f).read_bytes())
rows=read(plan['gold'])['rows']
p=Path(plan['treebank'])
W=collections.defaultdict(collections.Counter)
for b in p.read_text('utf8').split('\n\n'):
 if not b.strip():continue
 sid=re.search('^# sent_id = (.+)$',b,re.M)[1]
 if sid.startswith('reviews-'):continue
 w.check()
 table={l[0]:l for l in (x.split('\t')for x in b.splitlines())if l[0].isdigit()}
 for id,l in table.items():
    if l[3]!='NOUN' or not l[2].isalpha():continue
    k=l[2].lower()
    g=table.get(l[6])
    if g and g[3]in ['NOUN','VERB','ADJ','PROPN']:W[k][(l[7],g[2].lower())]+=1
    if g and g[3]=='VERB':W[k][('verb',g[2].lower())]+=1
    for m in table.values():
        if m[6]==id and m[3]in ['ADJ','NOUN','VERB']:W[k][('r'+m[7],m[2].lower())]+=1

guard()
# No review text in the feature count matrix. Gold dependency edges in non-review TRAIN only.
labels={s:collections.defaultdict(set) for s in ['train','dev']}
for r in rows:
    if r['split'] in labels:
        for u,v,t,l,y in r['hits']:
            if y.startswith('n.'):labels[r['split']][l].add(y)
tr,de=labels['train'],labels['dev']
new=set(de)-set(tr)
def select(words,d):
    return sorted(l for l in words if len(d[l])==1 and len(W.get(l,{}))>=3 and len(encode(' '+l))==1)
train=select(tr,tr); dev=select(new,de)
words=train+dev
n=len(train);m=len(words)
assert len(dev)>0 and not set(train)&set(dev) and m<1500
classes=sorted(set.union(*[tr[l] for l in train]))
gold=[next(iter(d[l])) for d,g in [(tr,train),(de,dev)] for l in g]
Y=torch.tensor([[float(t==g)for t in classes]for g in gold[:n]],dtype=torch.float64)
assert Y.sum()==n
df=collections.Counter(f for l in W for f in W[l])
indices={v:i for i,v in enumerate(sorted(v for v in df if df[v]>=2))}
assert len(indices)<15000
X=torch.zeros((m,len(indices)),dtype=torch.float64)
for i,l in enumerate(words):
    for f,num in W[l].items():
        if f in indices:X[i,indices[f]]=math.log1p(num)*math.log((1+len(W))/(1+df[f]))
guard()
table=torch.load(plan['base'],weights_only=True,map_location='cpu',mmap=True)['table'][0]
net=Binder(torch.load(plan['parent'],weights_only=True,map_location='cpu')['model'],'usage').eval()
before={k:t.clone()for k,t in net.state_dict().items()}
ids=[encode(' '+l)[0]for l in words]
assert len(set(ids))==m
emb=table[ids].half()
ix,weights=net.static(emb)
guard()
i2,w2=net.static(emb)
assert torch.equal(ix,i2) and torch.equal(weights,w2) and weights.shape==(m,8)
assert all(torch.equal(t,before[k])for k,t in net.state_dict().items())
A=torch.zeros(m,1024,dtype=torch.float64)
A.scatter_(-1,ix,weights.double())
assert torch.allclose(A.sum(1),torch.ones(m,dtype=A.dtype),atol=1e-5)
# Probe fits labels on train nouns only. Compression uses unlabeled contexts of both sets.
def gram(t):
    u=F.normalize(t.double())
    return u@u.T
def decode(G):
    coef=torch.linalg.solve(G[:n,:n]+torch.eye(n,dtype=G.dtype),Y)
    scores=G[n:,:n]@coef
    assert scores.isfinite().all()
    return [classes[i]for i in scores.argmax(1).tolist()]
guard()
prior=read(plan['prior'])
assert words==prior['train']+prior['dev'] and gold[n:]==prior['y']
assert (m,n,X.shape[1])==(653,605,6417)
xx=X@X.T
def cos(g):
    r=g.diagonal().clamp_min(1e-22).rsqrt()
    return g*r[:,None]*r[None,:]
I=torch.eye(m,dtype=torch.float64)
L=A@A.T
E=torch.linalg.eigvalsh(L)
def proj(d):return torch.linalg.solve(L+d*I,L)
H=proj(.04)
Z=H.diagonal().diag()
O=H-Z
P=H@X
# Verify algebra against actual write/read; N can exceed the number of effective slots.
V=A.T@torch.linalg.solve(L+.04*I,X)
assert torch.allclose(A@V,P,atol=1e-9,rtol=1e-9)
alphas=[1.,.5,.25,.125,0.]
panels={'raw':I,'old':H,'diag':Z,'other_only':O,'train_mix':torch.cat([H[:n],Z[n:]]),
        'eval_mix':torch.cat([Z[:n],H[n:]]),'iso':H/H.diagonal()[:,None]}
for alpha in alphas[1:-1]:panels['scale_'+str(alpha)]=Z+alpha*O
for d in [.004,.0004,.00004]:
    panels['ridge_'+str(d)]=proj(d)
pred={}
report={}
def assess(k,T,xx=xx):
    guard()
    cross=T@xx
    gg=cross@T.T
    g=cos(gg)
    pred[k]=decode(g)
    diag=(cross.diagonal()/((xx.diagonal()*gg.diagonal()).clamp_min(1e-18)).sqrt())[n:]
    yy=gold[n:]
    report[k]=dict(correct=sum(i==j for i,j in zip(pred[k],yy)),mean_cos=float(diag.mean()),
       lowest_cos=float(diag.min()),held_self=float(T.diagonal()[n:].mean()),
       other_ratio=float(((T-T.diagonal().diag()).square().sum(1)/T.square().sum(1).clamp_min(1e-20))[n:].mean()))
    return g
gs={k:assess(k,t) for k,t in panels.items()}
assert pred['diag']==pred['raw']==prior['pred']['contexts']
assert pred['iso']==pred['old']==prior['pred']['compressed']
assert (gs['diag']-gs['raw']).abs().max()<1e-12
assert (gs['iso']-gs['old']).abs().max()<1e-12
# Raw magnitude of a donor scales cross-talk; replace it by unit norm before write.
assess('unit_write',H,cos(xx))
assess('unit_small',panels['ridge_0.0004'],cos(xx))
guard()
# Compare shuffled and same-mass random addresses. Same 8 weights, different collisions.
g=torch.Generator().manual_seed(856)
null=[]
for j in range(16):
    guard()
    B=torch.zeros_like(A).scatter_(1,torch.rand(A.shape,generator=g).topk(8,1).indices,weights.double())
    t=B@B.T
    u=torch.linalg.solve(t+.04*I,t)
    pred0=decode(cos(u@xx@u.T))
    null.append(dict(correct=sum(x==y for x,y in zip(gold[n:],pred0)),mean_self=float(u.diagonal()[n:].mean())))
guard()
norms=X.norm(dim=1)
spill=O@X
relative=(spill.norm(dim=1)/(Z.diagonal()*norms).clamp_min(1e-12))
assert (norms[n:]>0).all()
donors=[]
for i in range(n,m):
    j=int((O[i].abs()*norms).argmax())
    donors.append([words[i],gold[i],words[j],float(relative[i]),float(O[i,j]),float(norms[i]),float(norms[j])])
summary=dict(conditions=report,null=null,mean_relative=float(relative[n:].mean()),overwhelmed=int((relative[n:]>1).sum()),
    min_eigen=float(E.min()),max_eigen=float(E.max()),rank=int((E>1e-10).sum()),train=n,dev=m-n,
    zero_context=int((norms==0).sum()),max_diag_gap=float((gs['raw']-gs['diag']).abs().max()),write_error=float((A@V-P).abs().max()))
with (root/'audit.json').open('x')as f:json.dump(summary,f,indent=1)
with (root/'local.json').open('x')as f:json.dump(dict(words=words,y=gold,donors=donors,pred=pred,idx=[list(t)for t in indices]),f)
rr,cc=X.nonzero(as_tuple=True)
with (root/'frozen.npz').open('xb')as f:np.savez(f,r=rr.numpy(),c=cc.numpy(),v=X[rr,cc].numpy(),address=A.numpy(),emb=emb.float().numpy(),ids=np.array(ids))
guard()
assert all(sha(f)==v for f,v in plan['files'].items())and not torch.cuda.is_initialized()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,updates=0,n=m,audit=sha(root/'audit.json'),stored=sha(root/'frozen.npz'),local=sha(root/'local.json'))))
print('CPU_PREFLIGHT_PASS')
