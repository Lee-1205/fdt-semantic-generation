"""Independent evaluation using stored outputs only."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1637 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<45 and shutil.disk_usage('.').free>82*2**30+513*2**20
A=Path('research/artifacts')
E=Path('../outputs/FDT_VERB_USAGE_20261221_evidence/')
def art(i):return A/('ed_v%s_dec17'%i)
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(f.read_text('utf-8-sig'))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
extra={}
def path(i,n):
    p=art(i)/n
    if p not in extra:extra[p]=sha(p)
    return p
def ar(i,n):return dict(np.load(path(i,n+'.npz'),allow_pickle=False))
def ob(i,n):return read(path(i,n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    guard()
    assert sum(p.stat().st_size for p in E.iterdir())+len(b.encode('utf8')) < 2**20
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)

def audit():
    jobs=[1778,1782]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1778,1782]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in []:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
        for k,v in plan['files'].items():
            if k not in hashes:hashes[k]=sha(k)
            assert hashes[k]==v
        if i in failed:assert f['status']=='STOPPED'
        else:
            h=f['report'];assert f['status']=='CPU_PREFLIGHT_PASS'and h['plan_SHA']==sha(art(i)/'proposal.json')
            assert h['calls']<=plan['max_calls'] and h['updates']==0 and not h['CUDA_initialized']
            reports.append(h)
        memory.append(f['memory'])
        size=sum(p.stat().st_size for p in art(i).rglob('*')if p.is_file());total+=size
        rows[i]=dict(status=f['status'],size=size,gone=ex['all_owned_processes_gone'],
            files={p.name:sha(p)for p in art(i).iterdir() if p.is_file()},report=f['report'])
    return dict(completed=len(reports),stops=failed,all_gone=True,bytes=total,
        min_available=min(x['min_ram']for x in memory),min_commit=min(x['min_commit']for x in memory),
        max_system_load=max(x['max_load']for x in memory),successful_min_drive=min(h['min_free']for h in reports),
        successful_peak_private=max(h['peak']for h in reports),steps=sum(h['calls'] for h in reports),
        seconds=sum(h['seconds']for h in reports),linear_solves=sum(h['solves'] for h in reports),neural_updates=0),rows,hashes


def inputs():
    q=ar('946c','choice');b=ar(1355,'boundaries');o=b['o'];a=ar(1758,'scoring')
    lab={o[i]+k:h for i,(_,row,_,_)in enumerate(ob(900,'scoring')['test'])for k,h in row}
    assert set(lab)==set(q['test'])and len(lab)==28375
    sel=np.array([lab[t]>=26 for t in q['test']])
    p=q['test'][sel];G=q['gold'][sel]
    assert len(G)==15415 and (G>=0).sum()==15266
    d=b['doc'][np.searchsorted(o,p,side='right')-1]
    assert len(set(d))==66 and not set(d)&set(ar(1354,'boundaries')['doc'])
    pos=ar(1759,'result')['pos'];index=np.full(o[-1],-1);index[pos]=np.arange(len(pos));i=index[p];seen=i>=0
    data=ar(1759,'result')
    x=np.where(seen,data['group'][i],-1)
    assert np.array_equal(d[seen],data['doc'][i[seen]])
    w=ar(1100,'dev_audit')['surface'][p]
    m=ar(1100,'dev')['mark'][p];g=ar(1758,'bank')['o']
    assert np.array_equal(ar(1100,'dev_audit')['family'][p][seen],a['f'][g[x[seen]]])
    inv={ (int(k),int(t)):j for j,(k,t)in enumerate(zip(np.repeat(np.arange(len(g)-1),np.diff(g)),a['h'])) }
    assert len(inv)==len(a['h'])
    gold=np.array([inv.get((r,h),-1)for r,h in zip(x,G)])
    return p,d,w,m,x,g,gold,i,G
cpu,rows,files=audit()
a=ar(1778,'results');b=ar(1782,'results');G=ar(1780,'permutation')['ids']
assert np.all(G!=np.arange(len(G))) and len(np.unique(G))==14097
for key in ['pos','group']:assert np.array_equal(a[key],b[key])
assert np.array_equal(a['pred'][:,:2],b['pred'][:,:2])
m=ob(1778,'protocol')['methods'][:8]+['null_'+s for s in ob(1782,'protocol')['methods'][2:12]]+['common']
v=np.column_stack([a['pred'][:,:8],b['pred'][:,2:12],ar(1759,'result')['pred'][:,0]])
p,d,s,tag,x,g,y,i,G=inputs()
# Target-blind check for any repeat of a neighbouring word under an identical predicate.
seen=i>=0
near=ar(1775,'dev')['idx']
bucket=defaultdict(set)
keys=ar(1758,'scoring')
owners={key:n for n,key in enumerate(keys['f'][g[:-1]])}
train=ar(1752,'scoring')['f'];guide=ar(1752,'answers')['goal']
for pos,(u,vv)in enumerate([(train[guide],ar(1775,'fit')['idx']),(ar(1757,'gloss')['f'],ar(1775,'gloss')['idx'])]):
    for j,(root,words)in enumerate(zip(u,vv)):
        if j%8192==0:guard()
        bucket[owners[root]].update(int(k) for k in words if k>=0)
hit=np.array([bool(r>=0 and bucket[r].intersection(near[t]))for r,t in zip(x,i)])
pred=v[i];ok=(pred==y[:,None])&(y>=0)[:,None]
detail={}
for k,mask in [('repeat',hit),('disjoint',~hit),('novel_multi',~hit&(np.diff(g)[x]>1))]:
    rowsel=mask&(y>=0)
    detail[k]=dict(n=rowsel.sum(),hits=ok[rowsel].sum(0))

disjoint=(y>=0)&~hit&(np.diff(g)[x]>1)
active=(near[i]>=0).any(1)
lex=ob(1096,'roots')
freq=ar(1761,'decoder')['natural_count']
top={};stats={}
def summarize(sel,base):
    groups,rev,count=np.unique(x[sel],return_inverse=True,return_counts=True)
    results=np.zeros((len(groups),ok.shape[1]),int)
    np.add.at(results,rev.ravel(),ok[sel])
    names=[lex[h]for h in keys['f'][g[groups]]]
    delta=results[:,4]-results[:,base]
    rank=np.argsort(-delta)
    return dict(n=sel.sum(),roots=len(groups),examples=[(names[j],count[j],delta[j],results[j,4],results[j,base])for j in rank[:5]],
        hits=results.sum(0),macro=(results/count[:,None]).mean(0),diff=delta.sum(),drops=(delta<0).sum(),wins=(delta>0).sum())
def gap(idx,z):
    return np.argsort(-(np.bincount(x[z],weights=ok[z,4].astype(int)-ok[z,idx])))[:1]
valid=y>=0
big=gap(10,valid);rare=gap(10,disjoint)
print('max',big,rare,lex[keys['f'][g[big[0]]]],lex[keys['f'][g[rare[0]]]])
for name,mask in [('eligible',valid),('poly',valid&(np.diff(g)[x]>1)),('without_max',valid&(x!=big[0])),
    ('novel_multi',disjoint),('novel_without_max',disjoint&(x!=rare[0])),
    ('no_natural',valid&(np.add.reduceat(freq,g[:-1])[x]==0)),('with_natural',valid&(np.add.reduceat(freq,g[:-1])[x]>0))]:
    z=summarize(mask,10)
    stats[name]=z
    print(name,z['examples'][:3],z['n'],z['roots'],z['wins'],z['drops'],z['hits'][[0,4,6,10,18]],z['macro'][[0,4,6,10,18]])
# Matched groups, equal weight per predicate and leave the largest contributor out.
pairs=defaultdict(list)
for j in np.flatnonzero(valid&(np.diff(g)[x]>1)):pairs[x[j],s[j],tag[j]].append(j)
by=defaultdict(list)
for (u,_,_),values in pairs.items():
    a,b=np.triu_indices(len(values),1)
    l=np.asarray(values)[a];r0=np.asarray(values)[b]
    keep=(d[l]!=d[r0])&(y[l]!=y[r0])
    if keep.any():by[u].append((ok[l[keep]]&ok[r0[keep]]).mean(0))
byroot=np.stack([np.mean(vv,0)for k,vv in by.items()])
print(len(byroot),byroot.mean(0))
support=np.array([len(bucket[k])for k in range(len(g)-1)])
print('support',support[rare],np.unique(freq[g[rare[0]]:g[rare[0]+1]]))
assert np.array_equal(stats['novel_multi']['hits'],detail['novel_multi']['hits'])
report=dict(stats=stats,groups=len(byroot),paired_root_macro=byroot.mean(0),methods=m)
write('influence',report)
write('influence_audit',dict(cpu=cpu,rows=rows,files=files,inputs={str(k):v for k,v in extra.items()}))
