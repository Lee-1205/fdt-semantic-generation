"""Independent, post-fit, no model execution."""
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

R=Path('research/artifacts')
audit=get(R/'ed_v944_dec17/audit.json')
tw={vocab[i]for i in audit['spellings']};tl=set(audit['lemma'])

raw={vocab[q]for q in np.unique(I[:o[30894]])}
assert not {i[1]for i in rows}.intersection(audit['docs'])
T=np.load('research/artifacts/ed_v915b_dec17/contrasts.npz')
assert np.array_equal(T['index'],index)
a,b,c=T['triples'].T
for i,j,k in zip(a,b,c):
    u,v,w=[rows[l]for l in (i,j,k)]
    assert len({u[1],v[1],w[1]})==3 and u[2:5]==v[2:5]==w[2:5] and u[-1]==v[-1]!=w[-1]
forms=np.array([rows[i][2]for i in a])
lemmas=np.array([rows[i][4]for i in a])
reserved=np.array([int(hashlib.sha256(('sense923:'+s).encode()).hexdigest(),16)%5==0 for s in lemmas])
seen=np.isin(forms,list(tw))
assert not seen[reserved].any()

test=index-(o[32229]-o[30894])
assert np.all(test>=0)
word=np.array([r[2]for r in rows]);lem=np.array([r[4]for r in rows])
lookup={w:i for i,w in enumerate(vocab)}
assert all(lookup.get(w,1)==i for i,w in zip(I[o[32229]+test],word))
assert (I[o[32229]+test]==1).sum()==213
labels=get(R/'ed_v942_dec17/translation.json')
gold=np.array([labels.get(r[4]+'%'+r[5],[-1])[0]for r in rows])
sup=np.load(R/'ed_v944_dec17/usage.npz')['size']
pr=dict(np.load(R/'ed_v945_dec17/predictions.npz'))
ptr=pr.pop('ptr');address=pr.pop('address')
left=ptr[test];width=ptr[test+1]-left
mx=width.max()
compiled=np.load(R/'ed_v942_dec17/definition.npz')
assert np.array_equal(width,np.diff(compiled['ext'])[I[o[32229]+test]])
assert mx<=np.diff(compiled['ext']).max() and mx>0 and np.array_equal(width[a],width[b]) and np.array_equal(width[a],width[c])
col=np.arange(mx)[None,:];valid=col<width[:,None]
dest=np.where(valid,left[:,None]+col,0)
cand=np.where(valid,address[dest],-2)
assert np.array_equal(cand[a],cand[b])and np.array_equal(cand[a],cand[c])
found=cand==gold[:,None]
ok=found.any(1)
assert not (found.sum(1)>1).any()
M=np.load(R/'ed_v934_dec17/margins.npz')
delta={k:M[k]for k in ('kc','post','mixed','continuous_128_normal','shared')}
tryfit=np.isin(word,list(tw));novel=~tryfit&~np.isin(lem,list(tl))
used=np.unique(T['triples'])
assert np.array_equal(seen,tryfit[a])
freq=np.zeros(len(test),bool);freq[used]=True
sets={'all':np.ones(len(word),bool),'mapped':ok,'multi':ok&(width>=2),'contrast':freq,'formed':tryfit,'held':novel,'multi_held':novel&ok&(width>=2)}
wstat={n:dict(count=int(m.sum()),words=len(set(word[m])),translated=int((m&(gold>=0)).sum()),available=int((m&ok).sum()),
   supported=int((m&ok&(sup[gold]>0)).sum()),arms={})for n,m in sets.items()}
instance={};choices={}
for k,values in pr.items():
    guard()
    scores=np.where(valid,values[dest],0.)
    peaked=np.where(valid,scores,-1.)
    mxs=peaked.max(1)
    top=valid&(peaked==mxs[:,None])
    win=(top&found).sum(1)/np.maximum(1,top.sum(1))
    if k=='same_stock':
        vs=np.load(R/'ed_v943_dec17/evidence.npz')['old']
        original=np.where(valid,vs[dest],0.)>0
        win*=original.any(1)
        assert original[used].any(1).all()
    instance[k]=win
    choices[k]=np.where(top.sum(1)==1,cand[np.arange(len(cand)),scores.argmax(1)],-1)
    for n,m in sets.items():
        wstat[n]['arms'][k]=[float(win[m].mean()),int(((top.sum(1)>1)&m).sum()),int(((choices[k]==gold)&m&ok).sum())]
    v=np.sqrt(scores)
    delta[k]=(v[a]*(v[b]-v[c])).sum(1)
    if k=='unsupervised':
        # Marginalize after routing instead of pooling first; group coordinates shared with V934.
        g=dict(np.load(R/'ed_v942_dec17/definition.npz'))
        for name in ['same_stock','unsupervised','with_prior']:
            guard()
            owner=np.repeat(np.arange(len(used)),width[used])
            slot=dest[used][valid[used]];h=address[slot]
            lo=g['offset'][h];count=g['offset'][h+1]-lo
            sub=np.repeat(lo-count.cumsum()+count,count)+np.arange(count.sum())
            mat=np.zeros((len(used),8023),'f')
            np.add.at(mat,(np.repeat(owner,count),g['group'][sub]),g['mass'][sub]*np.repeat(pr[name][slot],count))
            mat/=np.maximum(1.e-16,mat.sum(1,keepdims=True))
            np.sqrt(mat,out=mat)
            out=[]
            for j in range(0,len(a),128):
                u1,u2,u3=np.searchsorted(used,T['triples'][j:j+128]).T
                out.extend((mat[u1]*(mat[u2]-mat[u3])).sum(1))
            delta['routed_'+name]=np.array(out)
            del mat
assert np.max(abs(delta['train_frequency']))<1e-6
wins={k:np.where(abs(v)<=1.e-6,.5,(v>0).astype(float))for k,v in delta.items()}
comparisons=[('same_stock','post'),('routed_same_stock','post'),('unsupervised','post'),('unsupervised','kc'),('learned','kc'),('no_prior','learned'),('with_prior','kc'),('with_prior','prior_fit'),('with_prior','continuous_128_normal')]
def compare(m):
    words,ix,cnt=np.unique(forms[m],return_inverse=True,return_counts=True)
    n=len(cnt)
    if n==0:return dict(n=0)
    def avg(x):return np.bincount(ix.flatten(),weights=x[m])/cnt
    macro={k:avg(v)for k,v in wins.items()}
    rg=np.random.default_rng(946)
    ids=rg.integers(n,size=(3000,n))
    ci={}
    for l,r in comparisons:
        diff=macro[l]-macro[r];ci[l+' vs '+r]=[float(diff.mean()),*np.quantile(diff[ids].mean(1),[.025,.975]).tolist(),int((diff>0).sum()),int((diff<0).sum())]
    return dict(n=int(m.sum()),words=n,metrics={k:[float(macro[k].mean()),float(v[m].mean()),int((v[m]==.5).sum())]for k,v in wins.items()},diff=ci)
masks=dict(all=seen|~seen,supervised=seen,held=novel[a],reserved=reserved,unseen_strict=novel[a]&ok[a]&ok[c]&(sup[gold[a]]==0)&(sup[gold[c]]==0),both_trained=ok[a]&ok[c]&(sup[gold[a]]>0)&(sup[gold[c]]>0))
stats={}
for key,m in masks.items():guard();stats[key]=compare(m)
# Contrast positions have repetitions. A paired document resampling for top1 is secondary.
docs,doc_idx,doc_n=np.unique([r[1]for r in rows],return_inverse=True,return_counts=True)
rg=np.random.default_rng(946);ix=rg.integers(len(docs),size=(3000,len(docs)))
diff={}
for l,r in [('with_prior','train_frequency'),('with_prior','prior_fit'),('learned','train_frequency'),('unsupervised','train_frequency'),('no_prior','learned')]:
    gains=instance[l]-instance[r]
    num=np.bincount(doc_idx.flatten(),weights=gains)
    diff[l+' vs '+r]=[float(gains.mean()),*np.quantile(num[ix].sum(1)/doc_n[ix].sum(1),[.025,.975]).tolist()]
with (root/'metrics.json').open('x')as f:json.dump(dict(contrast=stats,choice=wstat,doc_diff=diff,n_docs=len(docs)),f,indent=1)
with (root/'margins.npz').open('xb')as f:np.savez(f,**delta,**masks)
with (root/'choice.npz').open('xb')as f:np.savez(f,gold=gold,usage=tryfit,novel=novel,test=test,width=width,**choices)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
