"""V953. Post-hoc decoder-free evaluation of frozen membership evidence. Read both independent outputs before ground truth."""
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


import re,zipfile
A=Path('research/artifacts')
variants={k:dict(np.load(A/('ed_v952_dec17/'+k+'.npz')))for k in ('full','scoped')}
def get(p):return json.loads((A/p).read_bytes())
truth=get('ed_v951_dec17/labels.json')
raw=get('ed_v951_dec17/sentences.json')
lookup=get('ed_v942_dec17/translation.json')
vocab=get('ed_v900_dec17/keys.json')['vocab']
w2={v:i for i,v in enumerate(vocab)}
names={}
with zipfile.ZipFile(A/'ed_v898_dec17/wordnet31.zip')as z:
    for line in z.open('wordnet31/index.sense'):
        k,offset,*rest=line.decode('latin1').split()
        if k in lookup:
            cl=int(k.split(':')[1])
            names[k.split('%')[0],offset]=(lookup[k][0],14 if cl==3 else cl-4 if cl<=17 else cl-3)
data=np.load(A/'ed_v900_dec17/split.npz')
o=data['offsets'];ids=data['ids']
train={tuple(ids[l:h])for l,h in zip(o[:30894],o[1:30895])}
def tokens(line):return re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',line.lower())
overlap=sum(tuple(w2.get(w,1) for w in tokens(s)) in train for s in raw)
assert overlap==0
arms=['graph','gloss','auto','freq','learned','no_prior','with_prior','prior_fit','base','context','fullnn']
def win(m):return np.where(np.abs(m)<=1.e-6,.5,(m>0).astype(float))
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
summary={}
for mode,r in variants.items():
    guard()
    idx=[];items=[];aa=[];bb=[];ca=[];cb=[];sign=[]
    for t,line in enumerate(raw):
        gt=truth[t//4];w=gt['target']
        (a,u),(b,v)=[names[w,gt[k]]for k in ('a','b')]
        lo,hi=r['o'][[t,t+1]if mode=='full'else[2*t,2*t+2]]
        inp=tokens(line)[:-1]
        if mode=='scoped':inp.remove('while')
        assert np.array_equal(r['x'][lo:hi],[w2.get(k,1)for k in inp])
        i,j=np.flatnonzero(r['x'][lo:hi]==w2[w])+lo
        idx.extend((i,j));aa.extend([a,a]);bb.extend([b,b]);ca.extend([u,u]);cb.extend([v,v])
        sign.extend([1,-1]if not t%2 else [-1,1])
    idx=np.array(idx);sign=np.array(sign)
    same=np.array(ca)==cb
    assert set(truth[j//8]['target']for j in np.flatnonzero(same))=={'court','ring'}
    records={}
    def cols(i,a,b):
        l,h=r['ptr'][i:i+2]
        q=r['key'][l:h]
        return l+int(np.flatnonzero(q==a)[0]),l+int(np.flatnonzero(q==b)[0])
    ka,kb=np.array([cols(*p)for p in zip(idx,aa,bb)]).T
    detail={}
    for arm in arms:
        v=r[arm]
        if v.ndim==1:
            pa,pb=v[ka],v[kb]
            top=np.array([v[l:h].max()for l,h in zip(r['ptr'][idx],r['ptr'][idx+1])])
        else:
            pa,pb=v[idx,ca],v[idx,cb]
            top=v[idx].max(1)
        margins=(pa-pb)*sign
        both=margins.reshape(-1,4).min(1)>1.e-6
        paired=margins.reshape(-1,2).sum(1)
        got=(np.where(sign>0,pa,pb)==top)
        ties=np.array([int((v[l:h]==t).sum())for l,h,t in zip(r['ptr'][idx],r['ptr'][idx+1],top)])if v.ndim==1 else (v[idx]==top[:,None]).sum(1)
        records[arm]=dict(distinct_coarse_18=float(win(margins[~same]).mean()),contrast=float(win(margins).mean()),both_orders=int(both.sum()),all_senses_or_class=float((got/ties).mean()),
             assigned=float(win(paired).mean()),tie=int((abs(paired)<=1.e-6).sum()),pairs_correct=int((margins.reshape(-1,2).min(1)>1.e-6).sum()))
        detail[arm]=dict(margins=margins.tolist(),pa=pa.tolist(),pb=pb.tolist(),best=(got/ties).tolist())
    # The two different phrasings have the same sense in opposite positions.
    # Compare all cross-phrasing pairs. Each noun is one resampling unit.
    m=np.zeros((len(idx),11218),'f')
    for i,k in enumerate(idx):
        l,h=r['subptr'][k:k+2]
        m[i,r['subidx'][l:h]]=np.sqrt(r['subprob'][l:h])
    features=dict(kc=unit(r['K'][idx]),sub=m,context=np.sqrt(r['context'][idx]),base=np.sqrt(r['base'][idx]))
    features['kc_sub']=np.concatenate([features['kc'],m],1)/np.sqrt(2.)
    groups={}
    for k,v in features.items():
        gram=(v@v.T).reshape(20,8,20,8)
        m0=[]
        for t in range(20):
            B=gram[t,:4,t,4:];s0=sign[8*t:8*t+4]
            diff=(B*s0[None,:]*s0[:,None]).sum(1)/2
            m0.append(np.r_[diff,(B.T*s0[None,:]*s0[:,None]).sum(1)/2])
        p=win(np.array(m0)).mean(1)
        groups[k]=dict(mean=float(p.mean()),per_word=p.tolist(),all_correct=int((p==1).sum()))
    summary[mode]=dict(results=records,transfer=groups)
    with (root/(mode+'_details.json')).open('x')as f:json.dump(detail,f,indent=1)
with (root/'metrics.json').open('x')as f:json.dump(dict(n=80,overlap=overlap,**summary),f,indent=1)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
