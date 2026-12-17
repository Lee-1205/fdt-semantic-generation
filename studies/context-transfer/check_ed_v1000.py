"""V1000. Separate scoring and matched interventions for withheld natural and authored English."""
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


A=Path('research/artifacts')
def get(p):return json.loads((A/p).read_bytes())
v=get('ed_v900_dec17/keys.json')['vocab']
w=[v.index(t)for t in 'serve serves served serving'.split()]
senses=get('ed_v998_dec17/audit.json')['serve']
sense={int(t[0]):k for k,t in senses.items()}
groups=['01079961','02714981','01182648','02416751']
labels=get('ed_v993_dec17/test_labels.json')
q=dict(np.load(A/'ed_v994_dec17/scoped.npz'))
r=dict(np.load(A/'ed_v999_dec17/test.npz'))
site=np.flatnonzero(np.isin(q['x'],w))
assert np.array_equal(np.searchsorted(q['row'][1:],site,side='right'),np.arange(32))
examples=[];report={}
for i,(pos,l) in enumerate(zip(site,labels)):
    lo,hi=q['ptr'][pos:pos+2];h=q['key'][lo:hi]
    assert len(h)>=16 and senses[l][0] in h
    item=dict(gold=l,site=int(pos),width=int(hi-lo))
    for mode,y in r.items():
        a=y[lo:hi]
        j=a.argmax();guess=sense.get(int(h[j]),'other:'+str(h[j])) if (a==max(a)).sum()==1 else 'tie'
        item[mode]=guess
    examples.append(item)
for mode in r:
    report[mode]=[sum(t['gold']==s and t[mode]==s for t in examples)for s in groups]
summary=dict(test=report)
q=dict(np.load(A/'ed_v973_dec17/scoped.npz'))
items=get('ed_v974_dec17/details.json')
scores=dict(np.load(A/'ed_v999_dec17/new.npz'))
summary['transfer']={}
for mode,val in scores.items():
    exact=[]
    for pair in items:
        both=[]
        for t in pair:
            p=t['site'];lo,hi=q['ptr'][p:p+2]
            h=q['key'][lo:hi];prob=val[lo:hi]
            assert t['gold']in h
            top=h[prob==max(prob)]
            both.append(int(len(top)==1 and top[0]==t['gold']))
        exact.append(both)
    exact=np.array(exact).all(1).reshape(3,6,2,16)
    summary['transfer'][mode]=dict(by_part=exact.sum((1,3)).tolist(),serve=exact[1,2].sum(1).tolist())
tag=np.load(A/'ed_v966_dec17/model.npz')['label']
ds=np.load(A/'ed_v900_dec17/split.npz');ids=ds['ids'];o=ds['offsets']
def win(m):return np.where(abs(m)<1.e-6,.5,(m>0).astype(float))
u=dict(np.load(A/'ed_v945_dec17/predictions.npz'))
obs=dict(np.load(A/'ed_v946c_dec17/choice.npz'))
Q=np.load(A/'ed_v915b_dec17/contrasts.npz')
a,b,c=Q['triples'].T
ix=obs['test']
forms=ids[o[32229]+ix[a]]
w,inv,count=np.unique(forms,return_inverse=True,return_counts=True)
l=u['ptr'][ix];n=obs['width']
assert np.array_equal(n,u['ptr'][ix+1]-l)
col=np.arange(max(n))[None,:]
keep=col<n[:,None]
k=np.where(keep,l[:,None]+col,0)
gold=(u['address'][k]==obs['gold'][:,None])&keep
summary['corpus']={}
for key,prob in dict(np.load(A/'ed_v999_dec17/corpus.npz')).items():
    pred=np.where(keep,prob[k],0.)
    best=(pred==pred.max(1,keepdims=True))&keep
    hit=(best&gold).sum(1)/np.maximum(1,best.sum(1))
    vec=np.sqrt(pred)
    delta=(vec[a]*(vec[b]-vec[c])).sum(1)
    macro=np.bincount(inv.flatten(),weights=win(delta))/count
    guess=np.where(best.sum(1)==1,u['address'][k[np.arange(len(k)),pred.argmax(1)]],-1)
    with (root/('corpus_'+key+'.npz')).open('xb')as f:np.savez(f,hit=hit,guess=guess,macro=macro)
    summary['corpus'][key]=dict(unique=int(((guess==obs['gold'])&(guess>=0)).sum()),top=float(hit.mean()),novel=float(hit[obs['novel']].mean()),macro=float(macro.mean()))

# Bootstrap documents only if doc partition tracked. Macro on matched triples resampled by spelling.
for field,code in [('hit','micro'),('macro','macro')]:
    def grab(k):return np.load(root/('corpus_'+k+'.npz'))[field]
    base=grab('with_prior')
    diff=grab('2489_fit0')-base
    rng=np.random.default_rng(1000)
    info=dict(delta=float(diff.mean()),improved=int((diff>0).sum()),worse=int((diff<0).sum()))
    if field=='macro':
        m=rng.choice(diff,(2000,len(diff))).mean(1)
        info['interval']=np.quantile(m,[.025,.975]).tolist()
    summary[code+'_test']=info
assert abs(summary['corpus']['all']['top']-.4802466960352423)<1e-9
with (root/'metrics.json').open('x')as f:json.dump(summary,f)
with (root/'panel.json').open('x')as f:json.dump(examples,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
