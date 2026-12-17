"""V932. Post-fit test of graph alone on natural occurrences."""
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
os.environ['MKL_NUM_THREADS']='1'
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

from contextual_ed_v932 import describe
T=np.load('research/artifacts/ed_v915b_dec17/contrasts.npz')
assert np.array_equal(T['index'],index)
a,b,c=T['triples'].T
forms=np.array([rows[i][2]for i in a])
M=np.load('research/artifacts/ed_v926_dec17/margins.npz')
G=dict(np.load('research/artifacts/ed_v929_dec17/graph.npz'))
x=I[o[30894]:];offset=o[30894:]-o[30894]
lookup={w:i for i,w in enumerate(vocab)}
assert all(i==lookup.get(word,1)for i,word in zip(x[index],(r[2]for r in rows)))
use=np.unique(T['triples']);stored={}
# Keep only the scored numeric rows. All context is computed before selection.
ctx=np.zeros((len(use),len(G['size'])),'f')
sent=np.searchsorted(offset[1:],index[use],side='right')
top={};missing=0;zero=0
for j in np.unique(sent):
    if j%32==0:guard()
    l,h=offset[j:j+2]
    ids,q,full=describe(x[l:h],G)
    for k in np.flatnonzero(sent==j):
        i=use[k];site=index[i]-l;w=q[site]
        if len(w):
            assert np.allclose(w[:,:2].sum(0),1.,atol=1e-5)
            zero+=int(np.linalg.norm(w[:,2])<1.e-6)
        else:missing+=1
        ctx[k]=full[site]
        stored[i]=w
ctx/=np.maximum(np.linalg.norm(ctx,axis=1,keepdims=True),1.e-7)
def dot(v,l,r):
    out=[]
    for j in range(0,len(l),200):
        guard()
        out.extend((v[np.searchsorted(use,l[j:j+200])]*v[np.searchsorted(use,r[j:j+200])]).sum(1))
    return np.array(out)
def group(i,j,k):
    if not len(stored[i]):return (0.,0.)
    u,v,w=[stored[z]for z in (i,j,k)]
    assert np.array_equal(u[:,0],v[:,0])and np.array_equal(u[:,0],w[:,0])
    def unit(q):return q/max(1e-6,np.linalg.norm(q))
    return (np.sqrt(u[:,1])@(np.sqrt(v[:,1])-np.sqrt(w[:,1])),unit(u[:,2])@(unit(v[:,2])-unit(w[:,2])))
post,resid=np.array([group(i,j,k)for i,j,k in zip(a,b,c)]).T
delta={k:M[k]for k in ('kc','prior_mix','continuous_128_normal','sets_768_normal')}
delta['shared']=dot(ctx,a,b)-dot(ctx,a,c)
delta['post']=post;delta['residual']=resid
delta['mixed']=.5*(delta['kc']+delta['shared'])
delta['bound']=.5*(delta['kc']+delta['residual'])
included=np.array([len(stored[i])>0 for i in a])

wins={k:np.where(abs(v)<=1.e-6,.5,(v>0).astype(float)) for k,v in delta.items()}
def stats(mask):
    vocab_ids,ix,count=np.unique(forms[mask],return_inverse=True,return_counts=True)
    n=len(vocab_ids)
    if not n:return dict(n=0)
    def avg(x):return np.bincount(ix.flatten(),weights=x[mask])/count
    macro={k:avg(v)for k,v in wins.items()}
    rg=np.random.default_rng(926)
    ids=rg.integers(n,size=(3000,n))
    ci={}
    for l,r in [(q,'kc') for q in ('post','residual','bound','shared','mixed')]:
        diff=macro[l]-macro[r];ci[l+' vs '+r]=[float(diff.mean()),*np.quantile(diff[ids].mean(1),[.025,.975]).tolist(),int((diff>0).sum()),int((diff<0).sum())]
    return dict(n=int(mask.sum()),words=n,metrics={k:[float(macro[k].mean()),float(v[mask].mean()),float(delta[k][mask].mean())]for k,v in wins.items()},diff=ci)

answer={}
for name,mask in dict(all=a>=0,available=included,reserved=M['reserved'],new_both=M['new_both']).items():
    guard();answer[name]=stats(mask)
with (root/'score.json').open('x')as f:json.dump(dict(n=len(use),no_prior=missing,still=zero,score=answer),f)
with (root/'margins.npz').open('xb')as f:np.savez(f,**delta)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
