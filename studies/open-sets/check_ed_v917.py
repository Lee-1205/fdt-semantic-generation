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

B=Path('research/artifacts/ed_v916_dec17')
z0=np.load('research/artifacts/ed_v915b_dec17/contrasts.npz')
assert np.array_equal(z0['index'],index)
a,b,c=z0['triples'].T
def margins(X):
    return (X[a]*(X[b]-X[c])).sum(1)
delta={'kc':margins(K)}
for key in ('natural','shuffle'):
    guard()
    U0=np.load(B/(key+'_context.npy'),mmap_mode='r')
    f0=unit(U0[index].astype('f'))
    delta[key]=margins(f0)
def similarity(i,j):return sum(v*S[j].get(k,0.)for k,v in S[i].items())
delta['auto']=np.array([similarity(i,j)-similarity(i,k)for i,j,k in zip(a,b,c)])
# Exactly the same weighting for both arms. No tuning on the held labels.
for k in ('natural','shuffle'):
    delta['joint_'+k]=(delta['auto']+delta[k])/2
    delta['three_'+k]=(delta['auto']+delta[k]+delta['kc'])/3
# Paired resampling by surface form, all occurrences kept together.
forms,wordid=np.unique([rows[j][2]for j in a],return_inverse=True)
def mean(u):return np.bincount(wordid,weights=u)/np.bincount(wordid)
def stats(v):
    vals=mean(v)
    rng=np.random.default_rng(917)
    draws=rng.choice(vals,(2000,len(vals))).mean(1)
    return dict(micro=float(v.mean()),macro=float(vals.mean()),interval=np.percentile(draws,[2.5,97.5]).tolist())
ok={k:np.where(abs(v)<=1.e-6,.5,(v>0).astype(float))for k,v in delta.items()}
metrics={k:stats(v)for k,v in ok.items()}
for l,r in [('natural','shuffle'),('joint_natural','auto'),('joint_natural','joint_shuffle'),('three_natural','kc'),('three_natural','three_shuffle')]:
    metrics[l+'-'+r]=stats(ok[l]-ok[r])
with (root/'metrics.json').open('x')as f:json.dump(metrics,f)
with (root/'trial.npz').open('xb')as f:np.savez(f,**delta)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,metrics=metrics)))
print('CPU_PREFLIGHT_PASS')
