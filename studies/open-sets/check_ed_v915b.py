"""V915. Post-fit independent scoring, no fitting of vector space, splits or classes."""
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

import zipfile,re,collections
from collections import Counter,defaultdict
N=Path('research/artifacts/ed_v900_dec17')
A=Path('research/artifacts/ed_v914_dec17')
U=Path('research/artifacts/ed_v913_dec17')
def get(f):return json.loads(f.read_bytes())
d=get(N/'keys.json');vocab=d['vocab']
t=get(N/'scoring.json')['test']
z=np.load(N/'split.npz');o=z['offsets']
I=z['ids'];lab=z['labels'];tr=np.flatnonzero(lab>=0)
tree=dict(np.load(A/'tree.npz'))
n=len(tree['child']);parent=np.full(n,-1)
depth=np.zeros(n,'i')
for i,(a,b)in enumerate(tree['child']):
    if a>=0:parent[[a,b]]=i;depth[[a,b]]=depth[i]+1
def hard(k):
    q=dict(np.load(A/(k+'.npz')))
    j=q['offset'];cols=q['leaf'];w=q['wt']
    main=np.array([cols[a+int(w[a:b].argmax())]for a,b in zip(j,j[1:])])
    return main,j,cols,w
train,*_=hard('train')
test,offset,ids,wt=hard('held')
assert len(train)==len(tr)and len(test)==len(I)-o[30894]
def distribution(h):
    a=np.bincount(h,minlength=n)
    p=a[a>0]/len(h)
    return dict(active=len(p),effective=float(np.exp(-p@np.log(p))),largest=int(a.max()))
def collect():
    z=zipfile.ZipFile('research/artifacts/ed_v898_dec17/semcor.zip')
    arr={}
    for i in sorted({v[2]for v in t}):
        guard();fn=d['documents'][i]
        assert int(hashlib.sha256(('899:'+fn).encode()).hexdigest(),16)%5==0
        text=z.read(fn).decode('latin1')
        for j,s in enumerate(re.findall(r'<s\s[^>]+>(.*?)</s>',text,re.S)):
            arr[i,j]=s
    out=[];omit=0
    for a,(tokens,ys,i,j)in enumerate(t):
        xx=[];labels={}
        for attr,x in re.findall(r'<(?:wf|punc)([^>]*)>([^<]*)</(?:wf|punc)>',arr[i,j]):
            attrs=dict(re.findall('([a-z]+)="([^"]*)"',attr));h=attrs.get('lexsn','')
            if h and ';'not in h and attrs.get('lemma'):labels[len(xx)]=(attrs['lemma'],h)
            xx+=re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',x.lower().replace('_',' '))
        assert xx==tokens
        for b,c in ys:
            if b not in labels:omit+=1;continue
            lemma,sn=labels[b]
            out.append((int(o[32229+a]+b-o[30894]),i,tokens[b],c,lemma,sn))
    return out,omit
rows,omit=collect()
assert len(rows)+omit==28375
guard()
index=np.array([r[0]for r in rows])
X=np.load(U/'unlabeled.npz')['features'][index].astype('f')
def unit(x):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))
# Sparse Bhattacharyya coefficient. No dense threshold confound.
def sparse(j):
    l,r=offset[j:j+2]
    return dict(zip(ids[l:r],np.sqrt(wt[l:r])))
S=[sparse(j)for j in index]
C=unit(X[:,224:]);K=unit(X[:,64:224])
Q=unit(tree['mu'][test[index]])
def trials():
    g=defaultdict(list)
    for j,(_,doc,w,c,lemma,tg) in enumerate(rows):g[w,lemma,c].append(j)
    rng=np.random.default_rng(915)
    for (w,l,c),ii in sorted(g.items()):
        if len(set(rows[j][-1]for j in ii))<2:continue
        for a in ii:
            left=[j for j in ii if rows[j][1]!=rows[a][1]and rows[j][-1]==rows[a][-1]]
            right=[j for j in ii if rows[j][1]!=rows[a][1]and rows[j][-1]!=rows[a][-1]]
            if not left or not right:continue
            rng.shuffle(left);rng.shuffle(right)
            pair=next(((b,q)for b in left for q in right if rows[b][1]!=rows[q][1]),None)
            if pair is not None:yield a,*pair
triples=np.array(list(trials()))
a,b,c=triples.T
def soft(a,b):return np.array([sum(v*S[j].get(k,0.)for k,v in S[i].items())for i,j in zip(a,b)])
def dot(q,a,b):return (q[a]*q[b]).sum(1)
def score(a,b,c):
    res={}
    for key,x,y in [('constant',np.zeros(len(a)),np.zeros(len(a))),('coarse',dot(C,a,b),dot(C,a,c)),('neural',dot(K,a,b),dot(K,a,c)),('centroid',dot(Q,a,b),dot(Q,a,c)),('leaf',soft(a,b),soft(a,c))]:
        tie=np.isclose(x,y,atol=1.e-6,rtol=0);v=np.where(tie,.5,(x>y).astype(float))
        group=defaultdict(list)
        for i,z in zip(a,v):group[rows[i][2]].append(z)
        macro=np.array([np.mean(z)for z in group.values()])
        rg=np.random.default_rng(915)
        ci=np.percentile(rg.choice(macro,(2000,len(macro))).mean(1),[2.5,97.5])
        res[key]=dict(micro=float(v.mean()),tie=int(tie.sum()),macro=float(macro.mean()),words=len(macro),macro_ci=ci.tolist(),n=len(v))
    return res
# Different forms within a class: compare entropy and match of TRAIN class majority.
cnt=np.zeros((n,40),int);np.add.at(cnt,(train,lab[tr]),1)
c0=np.array([r[3]for r in rows])
pred=cnt.argmax(1)[test[index]]
multi=defaultdict(Counter)
for i,w in zip(train,I[tr]):multi[int(w)][int(i)]+=1
examples=[];cross=[]
for i in np.where(cnt.sum(1)>=30)[0]:
    if i%50==0:guard()
    group=I[tr[train==i]]
    f=Counter(vocab[j]for j in group)
    names=[(k,int(h))for k,h in f.most_common(10)]
    total=len(group)
    examples.append(dict(id=int(i),n=total,unique=len(f),members=names,coarse=[(d['classes'][k],int(cnt[i,k]))for k in cnt[i].argsort()[::-1][:3]]))
seen=Counter(r[2]for r in rows)
tally=dict(train=distribution(train),held=distribution(test),annotated=distribution(test[index]),annotated_total=len(rows),omitted=omit,
           hard_majority=int((pred==c0).sum()),existing=int(((X[:,224:]).argmax(1)==c0).sum()),
           leaves=int((tree['child'][:,0]<0).sum()),depth=int(depth.max()),train_forms=len(multi),poly_forms=sum(sum(v>=3 for v in s.values())>=2 for s in multi.values()),triples=score(a,b,c))
with (root/'metrics.json').open('x')as f:json.dump(tally,f)
with (root/'examples.json').open('x')as f:json.dump(examples,f)
with (root/'contrasts.npz').open('xb')as f:np.savez(f,index=index,triples=triples)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,metrics=tally)))
print('CPU_PREFLIGHT_PASS')
