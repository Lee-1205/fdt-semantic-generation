"""V1098. Post-hoc independent scoring on whole panels. No fitting."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from collections import Counter
A=Path('research/artifacts')
def path(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(path(i,n+'.json').read_bytes())
def load(i,n):return dict(np.load(path(i,n+'.npz')))
a=load(1096,'model')
v=read(900,'keys')['vocab']
r=read(1096,'roots')
z=load(900,'split')
ix={w:i for i,w in enumerate(v)}
out={}
for name in ('soft','hard'):
    q=a[name]
    p=q**2
    n=p.sum(0);pr=n/n.sum()
    out[name]=dict(total=int((p>0).sum()),active=int((n>0).sum()),dominant=len(np.unique(q.argmax(1))),
        eff=float(np.exp(-(pr*np.log(pr)).sum())),largest=float((p.max(0)/n).max()),
        min_roots=int((p>0).sum(0).min()),median_roots=float(np.median((p>0).sum(0))),
        n_eff_min=float((n*n/(p*p).sum(0)).min()))
guard()
# Independent fine lexical comparison conditioned on broad class. Match frequency, exclude prefix and containment.
indices=np.array([ix.get(w,1)for w in r])
tag=z['ix'][indices,0];cat=z['parent'][tag]
valid=(z['weight'][indices,0]>.999)&(tag>=40)
freq=np.floor(np.log2(a['counts'])).astype(int)
def diff(i,j):
    x,y=r[i],r[j]
    return x[:3]!=y[:3] and x not in y and y not in x
sel=np.flatnonzero(valid)
rng=np.random.default_rng(1098)
sets=[]
for i in sel:
    pos=sel[tag[sel]==tag[i]]
    neg=sel[(tag[sel]!=tag[i])&(cat[sel]==cat[i])]
    for j in pos:
        if not diff(i,j):continue
        ok=[k for k in neg[freq[neg]==freq[j]] if diff(i,k) and diff(j,k)]
        if ok:sets.extend((i,j,k)for k in rng.choice(ok,min(len(ok),8),replace=False))
    if len(sets)%128==0:guard()
i,j,k=np.array(sets).T
def win(d):return np.where(abs(d)<1.e-6,.5,(d>0).astype(float))
def stats(s,keys,groups):
    guard()
    key,s0,inv=np.unique(keys,return_index=True,return_inverse=True)
    y=np.bincount(inv,weights=s)/np.bincount(inv)
    _,g=np.unique(groups[s0],return_inverse=True)
    n=np.bincount(g);tot=np.bincount(g,weights=y)
    sample=np.random.default_rng(1098).integers(0,len(n),size=(2000,len(n)))
    ci=np.percentile(tot[sample].sum(1)/n[sample].sum(1),[2.5,97.5])
    return dict(n=len(s),words=len(key),groups=len(n),mean=float(y.mean()),ci=ci.tolist())
def compare(x,i,j,k):
    a=[]
    for s in range(0,len(i),512):
        guard();d=slice(s,s+512)
        a.extend((x[i[d]]*(x[j[d]]-x[k[d]])).sum(1))
    return win(np.array(a))
def norm(q):return q/np.maximum(1.e-7,np.linalg.norm(q,axis=1,keepdims=True))
def drop(q):
    v=q.copy();v[np.arange(len(v)),v.argmax(1)]=0
    return norm(v)
out['families']={}
for name,x in [('lex',a['lex']),('vec',a['vec']),('hard',a['hard']),('soft',a['soft']),('removed',drop(a['soft'])),('permuted',a['soft'][rng.permutation(len(r))])]:
    scores=compare(x,i,j,k)
    test=~a['train'][i]
    out['families'][name]=[stats(scores,i,tag[i]),stats(scores[test],i[test],tag[i[test]])]
guard()
# Same spelling, lemma and coarse label across three different documents.
u=load(1097,'natural')
base=z['offsets'][32229]
word=z['ids'][base:]
tr=load('915b','contrasts')
obs=load('946c','choice')
assert np.array_equal(tr['index']-(base-z['offsets'][30894]),obs['test'])
a1,b1,c1=tr['triples'].T
sites,back=np.unique(obs['test'][tr['triples']],return_inverse=True)
i,j,k=back.reshape(-1,3).T
X=word[sites]
assert np.array_equal(X[i],X[j]) and np.array_equal(X[j],X[k])
row=a['address'][X]
kp=a['soft'][row];kp[row<0]=0
ctx=u['context'][sites]
cue=norm(np.maximum(ctx@norm(a['D'][:,96:]).T-.12,0))
full=norm(kp*(.25+4*np.maximum(ctx@norm(a['D'][:,96:]).T-.12,0))+.3*cue)
sub=np.zeros_like(kp);sub[np.arange(len(row))[:,None],u['code'][sites]]=u['mass'][sites]
assert abs((sub*full).sum(1)-(sub*sub).sum(1)).max()<.001
out['context']={}
for n,q in [('base',kp),('continuous',ctx),('cue',cue),('joined',full),('packet24',norm(sub)),('scrambled',full[rng.permutation(len(row))])]:
    out['context'][n]=stats(compare(q,i,j,k),X[i],X[i])
guard()
# Evaluate predicted roots and grammatical form separately.
E=read(1097,'analysis')
def flatten(y):return [t for s in y for t in s]
words=flatten(read(1093,'dev_words'));tags=flatten(read(1093,'dev_tags'))
bank=read(1094,'grammar')
packet=load(1097,'web')
T=('VB','VBP','VBZ','VBD','VBN','VBG','NN','NNS')
u=np.array([w.lower()for w in words])
lem,tg=np.array(tags).T
valid=np.array([w.isascii()and w.isalpha()and t.isascii()and t.isalpha()for w,t in zip(u,lem)])&np.isin(tg,T)
verb=valid&np.isin(tg,T[:6])
novel=valid&np.array([w not in bank['seen']for w in u])
out['web']={}
for name,p in E.items():
    l,t=np.array(p).T
    res={}
    for j,d in [('all',valid),('verbs',verb),('changed',valid&(u!=lem)),('unknown',novel),('ed',verb&np.char.endswith(u,'ed'))]+[(k,valid&(tg==k))for k in T]:
        res[j]=[int(d.sum()),int((d&(l==lem)).sum()),int((d&(t==tg)).sum()),int((d&(l==lem)&(t==tg)).sum()),int((d&(packet['weight'][:,0]>0)&(l==lem)&(t==tg)).sum())]
    out['web'][name]=res
out['web']['digits']=[int((packet['number']>=0).sum()),sum(str(int(n))==s for s,n in zip(words,packet['number'])if n>=0)]
# Noun and verb labels are used only for scoring.
out['scope']=dict(roots=len(r),training=int(a['train'].sum()),held=int((~a['train']).sum()),web_words=len(words),natural_units=len(word),natural_covered=int((a['address'][word]>=0).sum()))
with (root/'summary.json').open('x')as f:json.dump(out,f,indent=1)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
