"""V855. Offline lexical probes on web English. CPU, no checkpoint updates."""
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
def project(A):
    g=A@A.T
    return torch.linalg.solve(g+.04*torch.eye(m,dtype=g.dtype),g)
def compress(H):
    return gram(H@X)
rng=np.random.default_rng(855)
def shuffle(x):
    perm=np.arange(m)
    for split in [train,dev]:
        for b in sorted(set(int(math.log2(len(W[l])))for l in split)):
            sub=[words.index(l)for l in split if int(math.log2(len(W[l])))==b]
            perm[sub]=rng.permutation(sub)
    return x[perm]
def score(G):
    coef=torch.linalg.solve(G[:n,:n]+torch.eye(n,dtype=G.dtype),Y)
    logits=G[n:,:n]@coef
    assert logits.isfinite().all()
    return [classes[i]for i in logits.argmax(-1).tolist()]
guard()
H=project(A)
K=gram(emb)
M=gram(A)
U=gram(X)
P=compress(H)
G={'embedding':K,'anchors':M,'contexts':U,'compressed':P,'embedding_context':(K+U)/2,'anchors_compressed':(M+P)/2}
pred={k:score(g) for k,g in G.items()}
pred['majority']=[classes[int(Y.sum(0).argmax())]]*(m-n)
def metrics(a,b):
    diff=[int(x==g)-int(y==g)for x,y,g in zip(pred[a],pred[b],gold[n:])]
    u,v=diff.count(1),diff.count(-1)
    return dict(gains=u,losses=v,p=min(1.,2*sum(math.comb(u+v,k)for k in range(min(u,v)+1))/2**(u+v)))
def tally(x):
    return sum(y==t for y,t in zip(x,gold[n:]))
null=collections.defaultdict(list)
for _ in range(24):
    guard()
    ap=shuffle(A)
    null['shuffled_routing'].append(tally(score(compress(project(ap)))))
    null['shuffled_anchor'].append(tally(score(gram(ap))))
    null['shuffled_context'].append(tally(score(gram(shuffle(X)))))
guard()
summary=dict(train=n,dev=m-n,train_noun_types=len(tr),dev_noun_types=len(de),dev_unseen=len(new),dev_unique_label=sum(len(de[l])==1 for l in new),
    train_classes=len(classes),dev_classes=len(set(gold[n:])),outside_classes=sum(g not in classes for g in gold[n:]),non_review_nouns=len(W),
    features=len(indices),no_context_after_filter=int((X[n:].norm(dim=1)==0).sum()),
    occupied=int((A.sum(0)>0).sum()),self_weight=float(H.diagonal().mean()),correct={k:tally(v)for k,v in pred.items()},
    paired={a+'-vs-'+b:metrics(a,b)for a,b in [('anchors','embedding'),('compressed','contexts'),('anchors_compressed','embedding_context'),('compressed','majority'),('anchors','majority')]},
    shuffled=null)
assert all(sha(f)==v for f,v in plan['files'].items())and not torch.cuda.is_initialized()
guard()
for file,payload in [('aggregate',summary),('local_words',dict(train=train,dev=dev,y=gold[n:],pred=pred))]:
    with (root/(file+'.json')).open('x')as fd:json.dump(payload,fd,indent=1)
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,updates=0,n=m,aggregate=sha(root/'aggregate.json'))))
print('CPU_PREFLIGHT_PASS')
