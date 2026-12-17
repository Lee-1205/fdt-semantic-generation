"""V957. Post-hoc decoder-free evaluation of frozen membership evidence. Read both independent outputs before ground truth."""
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
variants={k:dict(np.load(A/('ed_v956_dec17/'+k+'.npz')))for k in ('full','scoped','random')}
def get(p):return json.loads((A/p).read_bytes())
truth=get('ed_v954_dec17/labels.json')
raw=get('ed_v954_dec17/sentences.json')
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
        gt=truth[t//16];w=gt['target']
        (a,u),(b,v)=[names[w,gt[k]]for k in ('a','b')]
        lo,hi=r['row'][t:t+2]
        inp=tokens(line)[:-1]

        assert np.array_equal(r['x'][lo:hi],[w2.get(k,1)for k in inp])
        i,j=np.flatnonzero(r['x'][lo:hi]==w2[w])+lo
        idx.extend((i,j));aa.extend([a,a]);bb.extend([b,b]);ca.extend([u,u]);cb.extend([v,v])
        sign.extend([1,-1]if not t%2 else [-1,1])
    idx=np.array(idx);sign=np.array(sign)
    same=np.array(ca)==cb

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
        records[arm]=dict(distinct_coarse=float(win(margins[~same]).mean()),contrast=float(win(margins).mean()),both_orders=int(both.sum()),all_senses_or_class=float((got/ties).mean()),
             assigned=float(win(paired).mean()),tie=int((abs(paired)<=1.e-6).sum()),pairs_correct=int((margins.reshape(-1,2).min(1)>1.e-6).sum()))
        detail[arm]=dict(margins=margins.tolist(),pa=pa.tolist(),pb=pb.tolist(),best=(got/ties).tolist())

    for k in ('no_prior','auto','graph','with_prior'):
        rec=records[k];acc=np.array(detail[k]['best']).reshape(12,2,4,2,2)
        rec['per_noun']=acc.mean((1,2,3,4)).tolist()
        rec['per_join']=acc.mean((0,1,3,4)).tolist()
        rec['strict_two']=int((acc.min(-1)==1).sum())
        rec['strict_all']=int((acc.min((2,3,4))==1).sum())
        rec['strict_two_orders']=int((acc.min((3,4))==1).sum())
        rec['binary_per_noun']=win(np.array(detail[k]['margins'])).reshape(12,-1).mean(-1).tolist()
    summary[mode]=dict(records=records,span_count=len(r['o'])-1)
    with (root/(mode+'_details.json')).open('x')as f:json.dump(detail,f,indent=1)
for name in ('x','key','ptr','row'):
    assert np.array_equal(variants['full'][name],variants['scoped'][name])
    assert np.array_equal(variants['full'][name],variants['random'][name])
assert summary['scoped']['span_count']==summary['random']['span_count']
rng=np.random.default_rng(957);q=rng.integers(12,size=(10000,12))
ci={}
for arm in ('no_prior','auto','graph','with_prior'):
    for key in ('per_noun','binary_per_noun'):
        for ref in ('full','random'):
            gap=np.array(summary['scoped']['records'][arm][key])-summary[ref]['records'][arm][key]
            ci[arm+' '+key+' vs '+ref]=[float(gap.mean()),*np.quantile(gap[q].mean(1),[.025,.975]).tolist(),int((gap>0).sum()),int((gap<0).sum())]
with (root/'metrics.json').open('x')as f:json.dump(dict(overlap=overlap,analysis=summary,ci=ci),f,indent=1)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
