"""V1104. After prediction only: absolute coverage, disjoint bases, same-address context swaps and clustered uncertainty; no neural calls."""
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
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from collections import defaultdict
z=load('946c','choice');sites=z['test'];gold=z['gold']
t=read(900,'scoring')['test']
ix=[];docs=[];spelling=[]
r=0
for words,ys,doc,_ in t:
    for j,_ in ys:
        ix.append(j+r);docs.append(doc);spelling.append(words[j])
    r+=len(words)
assert np.array_equal(ix,sites)and len(ix)==len(np.unique(sites))==28375 and r==153559
_,doc=np.unique(docs,return_inverse=True);assert len(set(doc))==66
vocab=read(1101,'vocab');parents=read(1101,'score_only');lookup={w:k for k,w in enumerate(vocab)}
truth=np.array([parents[h]if h>=0 else ''for h in gold])
y=np.array([lookup.get(w,-1)for w in truth])
a=load(1100,'fit_audit');b=load(1100,'dev_audit');d=load(1100,'dev')
base=load(1096,'model')['train'];train=load(1101,'targets')['at']
fitroot=a['family'][train];fitword=a['surface'][train]
rootid=b['family'][sites];wordid=b['surface'][sites];st=b['static'][sites]
assert base[fitroot].all() and (fitroot>=0).all()
has=rootid>=0;support=y>=0;seen=np.isin(rootid,fitroot)
unseen=has&~seen&~np.isin(wordid,fitword)
strict=unseen&~base[rootid]&~np.isin(st,fitroot)&(wordid>1)
novel=strict&z['novel']
# Only the frozen diagnostic metrics see labels.
q=dict(load(1103,'pred'));swap=q.pop('swap_index')[sites]
assert all(np.array_equal(d[k][sites],d[k][swap])for k in ('mark','p','pw'))
moving=swap!=sites
dest=np.full(r,-1,'i');dest[sites]=y
different=has&support&(dest[swap]>=0)&(dest[swap]!=y)&moving
pred={k:x[sites]for k,x in q.items()}
assert all((x>=0).all()and (x<len(vocab)).all() for x in pred.values())
ok={k:y==x for k,x in pred.items()}
g=defaultdict(set)
for j,h,u in zip(rootid,d['mark'][sites],y):
    if j>=0 and u>=0:g[j,h].add(u)
amb=np.array([len(g[j,h])>1 for j,h in zip(rootid,d['mark'][sites])])
parts=dict(all=gold>=-1,has_parent=truth!='',supported=support,known_supported=has&support,
   fit_seen=seen&support,unseen=unseen,unseen_supported=unseen&support,
   withheld=strict,withheld_supported=strict&support,strict_novel=novel,strict_novel_supported=novel&support,
   unknown_input=~has,ambiguous=amb&support,swap_valid=moving&has&support,swap_different=different)
assert (gold>=-1).all()
rng=np.random.default_rng(1104)
draw=rng.integers(0,66,(3000,66))
result={};examples={}
for part,k in parts.items():
    guard()
    idx=np.where(k)[0];den=len(idx)
    if not den:continue
    ct=np.bincount(doc[k],minlength=66)
    row=dict(n=den,docs=int((ct>0).sum()),roots=len(set(rootid[k]) - {-1}),support=int(support[k].sum()),
       hits={name:int(o[k].sum())for name,o in ok.items()},unique={name:len(set(o[k]))for name,o in pred.items()})
    pairs={}
    for name in ['form','prior','swap','drop1','scramble_p','no_p']:
        win=k&ok['joint']&~ok[name];lose=k&~ok['joint']&ok[name]
        num=np.bincount(doc,weights=win.astype(int)-lose.astype(int),minlength=66)
        rate=num[draw].sum(1)/np.maximum(ct[draw].sum(1),1)
        pairs[name]=dict(win=int(win.sum()),loss=int(lose.sum()),changed=int((k&(pred[name]!=pred['joint'])).sum()),
              delta_pp=100*(int(win.sum())-int(lose.sum()))/den,
              interval_pp=(100*np.quantile(rate,[.025,.975])).tolist())
    row['compared_to']=pairs
    result[part]=row
    if part in ('withheld_supported','swap_different','ambiguous'):
        for case,condition in [('joint_only',ok['joint']&~ok['prior']),('prior_only',~ok['joint']&ok['prior']),('miss',~ok['joint']&~ok['prior'])]:
            ex=[]
            for h in np.flatnonzero(k&condition):
                if any(e['surface']==spelling[h] for e in ex):continue
                ex.append(dict(at=int(sites[h]),surface=spelling[h],parent=str(truth[h]),pred={l:vocab[p[h]] for l,p in pred.items()}))
                if len(ex)>=6:break
            examples[part+'_'+case]=ex
alt=dict(n=int(different.sum()),joint_picks_donor=int(((pred['joint']==dest[swap])&different).sum()),
   swap_picks_donor=int(((pred['swap']==dest[swap])&different).sum()),exact_direction=int((ok['joint']&different&(pred['swap']==dest[swap])).sum()))
result['donor']=alt
record('evaluation',result)
record('examples',examples)
save('score',at=sites,reference=y,doc=doc,**parts)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
