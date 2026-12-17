"""V928. Reciprocal induction. Read-only evaluation of transfer to other documents."""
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

from reciprocal_ed_v927 import layout,view,unpack,predict
z0=dict(np.load('research/artifacts/ed_v927_dec17/model.npz'))
trees=unpack(z0)
T=np.load('research/artifacts/ed_v915b_dec17/contrasts.npz')
assert np.array_equal(T['index'],index)
a,b,c=T['triples'].T
forms=np.array([rows[i][2]for i in a])
v=np.array([r[2]for r in rows])
x=I[o[30894]:];sent=layout(o[30894:]-o[30894])
idx=x[index]
lookup={w:j for j,w in enumerate(vocab)}
assert all(i==lookup.get(tok,1) for i,tok in zip(idx,v))
assert (idx==1).sum()==213 and (idx[T['triples']]>1).all() and 1 not in trees
M=np.load('research/artifacts/ed_v926_dec17/margins.npz')
delta={k:M[k]for k in ('kc','prior_mix','continuous_128_normal','sets_768_normal')}
allowed=np.isin(idx[a],list(trees))
sim={}
for side,tg in [(-1,'L'),(1,'R')]:
    xside=view(x,sent,index,side,z0)
    sim[tg]=xside
    delta[tg]=(xside[a]*(xside[b]-xside[c])).sum(1)
delta['L+R']=.5*(delta['L']+delta['R'])
delta['mixLR']=.5*(delta['L+R']+delta['kc'])
output={};examples={};test={}
for mode in ['both','left','right']:
    logits=np.zeros((len(rows),int(max((m+1)//2 for _,_,m in z0['order']))),'f')
    logits[:,0]=1.
    for key,tree in trees.items():
        guard()
        m=np.flatnonzero(idx==key)
        if not len(m):continue
        l=sim['L'][m];r=sim['R'][m]
        p=predict(l,r,tree,mode)
        logits[m,:p.shape[1]]=p
        if mode!='both':continue
        # Independent views predict the opposite side using the mixture of leaf means.
        name=vocab[key];leaf=tree['kids'][:,0]<0
        for query,target,g in [('left',r,1),('right',l,0)]:
            gen=predict(l,r,tree,query)@tree['centers'][leaf,g]
            diff=((target-tree['centers'][0,g])**2).sum(1)-((target-gen)**2).sum(1)
            test.setdefault(name,{})[query]=[len(m),float(diff.mean())]
        if name in ('order','charge','run','case','see','line','form','reason','turn'):
            examples[name]=[[int(i),rows[i][3],rows[i][-1],int(p[j].argmax()),p[j].tolist()]for j,i in enumerate(m)]
    output[mode]=logits
    prob=np.sqrt(logits)
    delta[mode]=(prob[a]*(prob[b]-prob[c])).sum(1)
delta['augmented']=delta['kc']+delta['both']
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
    for l,r in [('both',q)for q in ('kc','L+R','left','right')]+[('mixLR','kc'),('augmented','kc')]:
        diff=macro[l]-macro[r];ci[l+' vs '+r]=[float(diff.mean()),*np.quantile(diff[ids].mean(1),[.025,.975]).tolist(),int((diff>0).sum()),int((diff<0).sum())]
    return dict(n=int(mask.sum()),words=n,metrics={k:[float(macro[k].mean()),float(v[mask].mean()),float(delta[k][mask].mean())]for k,v in wins.items()},diff=ci)

score={k:stats(mask)for k,mask in dict(all=allowed|~allowed,split=allowed,not_split=~allowed,reserved=M['reserved']).items()}
with (root/'test.json').open('x')as f:json.dump(dict(score=score,examples=examples,transfer=test),f)
with (root/'output.npz').open('xb')as f:np.savez(f,**delta,**{'weights_'+k:v for k,v in output.items()})
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
