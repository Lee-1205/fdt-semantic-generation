"""V1350. Measure semantic distinctions in the 24 selected addresses vs projected values on matched families and cross-document lexical contrasts. No fitting."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>108*2**30+18*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==14 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
from residual_ed_v1165 import project
a=dict(load(1096,'model'))
v=read(900,'keys')['vocab']
r=read(1096,'roots')
z=dict(load(900,'split'))
ix={w:i for i,w in enumerate(v)}
out={}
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

assert len(i)==104979
from components_ed_v1096 import unit
def as_dense(addr,mass):
    dense=np.zeros((len(addr),1024),'f')
    np.add.at(dense,(np.arange(len(addr))[:,None],addr),mass.astype('f'))
    return norm(dense)
def sparse(x):
    idx=np.argpartition(-x,23,axis=1)[:,:24];idx.sort(axis=1)
    w=np.take_along_axis(x,idx,axis=1).astype('f2')
    return idx,w
b=dict(load(1165,'codes'))
c=as_dense(b['address'],b['mass'])
D=a['D']
effect=project(b['address'],b['mass'],D,guard)
idx,w=sparse(a['soft'])
top=as_dense(idx,w);primary=project(idx,w,D,guard)
def count(v):
    m=(v.astype(float)**2)
    p=m.sum(0)/len(m);p=p[p>0]
    return dict(positive=int(np.count_nonzero(v)),active=len(p),effective=float(np.exp(-(p*np.log(p)).sum())),median=np.median((v>0).sum(0)).item())
out['usage']={'prior':count(top),'residual':count(c)}
out['families']={}
perms=np.random.default_rng(1350).permutation(len(D))
results={}
def code_score(label,x):
    tick();s=compare(x,i,j,k);results[label]=s
    test=~a['train'][i]
    out['families'][label]=[stats(s,i,tag[i]),stats(s[test],i[test],tag[i[test]])]
def project_w(v,base):
    return unit(v@base)
for key,X in [('vec',a['vec']),('prior_addr',top),('prior',primary),('residual_addr',c),('residual',effect),('residual_minus1',project_w(drop(c),D)),('residual_shuffle_keys',project_w(c,D[perms])),('residual_shuffle_rows',effect[rng.permutation(len(r))])]:
    code_score(key,X)
out['changes']={}
for x,y in [('residual','vec'),('residual','residual_addr'),('residual','residual_shuffle_keys'),('residual','prior')]:
    out['changes'][x+'-'+y]=stats(results[x]-results[y],i,tag[i])
save('families',index=i,peer=j,other=k,**results)
# Same spelling, lemma and coarse label across three different documents.
u=None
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

assert len(i)==8535
d=dict(load(1100,'dev'));a0=dict(load(1100,'dev_audit'))
assert np.array_equal(a0['surface'][sites],X)
p=as_dense(d['p'][sites],d['pw'][sites]);ctx=as_dense(d['c'][sites],d['cw'][sites])
U=project(d['p'][sites],d['pw'][sites],D,guard)
C=project(d['c'][sites],d['cw'][sites],unit(D[:,96:]),guard)
assert np.allclose(C,unit(ctx@unit(D[:,96:])),atol=1.e-5)
row=a0['family'][sites];lex=effect[row].copy();lex[row<0]=0
out['context']={};results={}
for m,Z in [('prior',U),('residual',lex),('context_addr',ctx),('context',C),('joint',norm(np.column_stack([U,C]))),('context_shuffle',C[rng.permutation(len(C))])]:
    tick();s=compare(Z,i,j,k);results[m]=s
    out['context'][m]=stats(s,X[i],X[i])
out['delta_context']=stats(results['joint']-results['prior'],X[i],X[i])
out['delta_project']=stats(results['context']-results['context_addr'],X[i],X[i])
save('context',sites=sites,index=i,peer=j,other=k,**results)
record('scores',out)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
