"""V948. Measure autonomous clusters separately: strongest qualifier is unseen neighboring words between the options."""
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
g=dict(np.load(A/'ed_v947b_dec17/structure.npz'))
v=dict(np.load(A/'ed_v947b_dec17/activation.npz'))
t=np.load(A/'ed_v915b_dec17/contrasts.npz')
x=np.load(A/'ed_v900_dec17/split.npz');o=x['offsets']
ix=t['index']+o[30894]-o[32229]
spell=x['ids'][o[32229]+ix]
a,b,c=t['triples'].T
assert np.array_equal(spell[a],spell[b]) and np.array_equal(spell[a],spell[c])
forms=spell[a]
width=np.array([len(np.unique(g['cluster'][l:h])) for l,h in zip(g['ptr'],g['ptr'][1:])]+[0])
eligible=width[g['addr'][forms]]>1
# Align compact sparse votes. Compare candidate B/C to A by square root affinities.
sel=np.full(o[-1]-o[32229],-1,'i')
sel[ix]=np.arange(len(ix))
i=sel[v['site']]
valid=i>=0
i=i[valid];col=v['edge'][valid];wt=v['votes'][valid]
N=len(ix)
total=np.bincount(i,weights=wt,minlength=N)
live=(total[a]>0)&(total[b]>0)&(total[c]>0)
def score(labels,exclude=False):
    guard()
    val=labels[col]
    base=int(labels.max()+1)
    ad=i.astype(np.int64)*base+val
    key,pos=np.unique(ad,return_inverse=True)
    weights=np.sqrt(np.bincount(pos.flatten(),weights=wt)/total[key//base])
    ptr=np.r_[0,np.bincount(key//base,minlength=N).cumsum()]
    start=ptr[a];length=ptr[a+1]-start
    row=np.repeat(np.arange(len(a)),length)
    z=np.repeat(start-length.cumsum()+length,length)+np.arange(len(row))
    def dot(ind):
        code=base*ind[row]+key[z]%base
        hit=np.minimum(len(key)-1,np.searchsorted(key,code))
        v0=np.bincount(row,weights=(key[hit]==code)*weights[hit]*weights[z],minlength=len(a))
        # If neither context activates the bank do not treat two zeros as a match.
        return v0
    u,r=dot(b),dot(c)
    return u-r,(u+r>0)
margin={};margin['direct'],overlap=score(np.arange(len(g['cluster'])))
margin['auto'],_=score(g['cluster'])
margin['null'],_=score(g['null'])
# Same center spelling in each trial: shuffle within each center only, 49 more draws.
rg=np.random.default_rng(948)
controls=[margin['null']]
sub=np.unique(g['addr'][forms[eligible]])
for turn in range(49):
    null=g['cluster'].copy()
    for w in sub:
        l,h=g['ptr'][w:w+2]
        rg.shuffle(null[l:h])
    controls.append(score(null)[0])
m=np.load(A/'ed_v946c_dec17/margins.npz')
margin['kc']=m['kc']
margin['topic']=m['shared']
margin['merged']=m['kc']+.5*margin['auto']*live
margin['kc_direct']=m['kc']+.5*margin['direct']*live
margin['continuous']=m['continuous_128_normal']
margin['kc_null']=m['kc']+.5*margin['null']*live
def win(x):return np.where(abs(x)<=1e-6,.5,(x>0).astype(float))
controls=np.array(controls)
def report(mask):
    words,idx,cnt=np.unique(forms[mask],return_inverse=True,return_counts=True)
    n=len(words)
    if not n:return dict(n=0)
    def avg(y):return np.bincount(idx.flatten(),weights=win(y[mask]))/cnt
    q={k:avg(v)for k,v in margin.items()}
    null=np.stack([avg(z)for z in controls]);q['null50']=null.mean(0)
    q['merged_null50']=np.mean([avg(margin['kc']+.5*z*live)for z in controls],0)
    bins=np.random.default_rng(948).integers(n,size=(3000,n))
    checks={}
    for k,r in [('auto','null50'),('auto','direct'),('merged','merged_null50'),('merged','kc')]:
        d=q[k]-q[r]
        checks[k+'-'+r]=[float(d.mean()),*np.quantile(d[bins].mean(1),[.025,.975]).tolist()]
    return dict(n=int(mask.sum()),forms=n,macro={k:float(v.mean())for k,v in q.items()},micro={k:float(win(v[mask]).mean())for k,v in margin.items()},
        ties={k:int((abs(v[mask])<=1.e-6).sum())for k,v in margin.items()},diff=checks,
        controls_above=int((null.mean(1)>=q['auto'].mean()).sum()))
tested=eligible&live
masks=dict(all=live|~live,split=eligible,live=tested,no_shared_cue=tested&~overlap,shared_cue=tested&overlap)
results={}
for k,q in masks.items():guard();results[k]=report(q)
with (root/'metrics.json').open('x')as f:json.dump(results,f,indent=1)
with (root/'margins.npz').open('xb')as f:np.savez(f,**margin,**masks,controls=controls)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
