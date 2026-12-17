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

D=Path('research/artifacts/ed_v918_dec17')
local=dict(np.load(D/'post.npz'))
store={k:np.sqrt(local['wt'][j:j+n])for k,j,n in local['rows']}
hit=np.array([ix in store for ix in index[a]])
def distance(i,j):
    if index[i]not in store:return 0.
    return float(store[index[i]]@store[index[j]])
delta={'local':np.array([distance(i,j)-distance(i,k)for i,j,k in zip(a,b,c)]),'kc':(K[a]*(K[b]-K[c])).sum(1)}
f=unit(np.load(B/'natural_context.npy',mmap_mode='r')[index].astype('f'))
delta['topic']=(f[a]*(f[b]-f[c])).sum(1)
delta['uncompressed']=.64*delta['kc']+.36*delta['topic']
delta['residual']=(delta['local']+delta['uncompressed'])/2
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

def sub(q):
    global wordid,forms
    forms,wordid=np.unique([rows[j][2]for j in a[q]],return_inverse=True)
    rr={k:stats(v[q])for k,v in ok.items()}
    for key in ['local','residual','uncompressed']:
        rr[key+'-kc']=stats((ok[key]-ok['kc'])[q])
    return dict(queries=int(q.sum()),words=len(forms),metrics=rr)
summary=dict(covered=sub(hit),all=sub(np.ones_like(hit)))
# Case audit. Same lemma, same lexicographer file and spelling. IDs used only to score.
vocab={v:i for i,v in enumerate(vocab)}
events=defaultdict(list)
for j,(ix,doc,word,c,l,tag) in enumerate(rows):
    if ix in store:events[word].append((ix,c,l,tag,doc,int(store[ix].argmax())))
cases={}
for word,ls in events.items():
    if len(ls)<6:continue
    cnt=Counter((t[2],t[3])for t in ls)
    if len(cnt)<2:continue
    table=defaultdict(Counter)
    for i,c,l,tag,doc,h in ls:table[str(h)][l+'%'+tag]+=1
    cases[word]=dict(n=len(ls),table=table)
with (root/'cases.json').open('x')as f:json.dump(cases,f)
with (root/'metrics.json').open('x')as f:json.dump(summary,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start,covered=int(hit.sum()))))
print('CPU_PREFLIGHT_PASS')
