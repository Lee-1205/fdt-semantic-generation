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
    jobs=[1761,1762]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1761,1762]:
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
def analysis(methods,values,main,refs):
    p,d,w,m,x,g,goal,i,G=inputs()
    seen=i>=0
    pred=values[i].copy();pred[~seen]=-1
    assert pred.shape==(len(p),len(methods))
    assert (pred[seen]>=g[x[seen],None]).all() and (pred[seen]<g[x[seen]+1,None]).all()
    ok=(pred==goal[:,None])&(goal>=0)[:,None]
    multi=seen&(np.diff(g)[x]>1)
    possible=goal>=0
    k=methods.index(main);base=methods.index('common')
    def compare(rows):
        u,l,c=np.unique(d[rows],return_inverse=True,return_counts=True)
        h=np.zeros((len(u),len(methods)),int);np.add.at(h,l.ravel(),ok[rows])
        q=np.random.default_rng(1756).integers(len(u),size=(3000,len(u)))
        ci={}
        for name in refs:
            b=methods.index(name)
            r=(h[:,k]-h[:,b])[q].sum(1)/c[q].sum(1)
            ci[name]=np.quantile(r,[.025,.975])
        return dict(size=int(rows.sum()),hits=ok[rows].sum(0),lower_upper=ci,ceiling=int((rows&possible).sum()))
    pairs=defaultdict(list)
    for j in np.flatnonzero(possible&multi):pairs[x[j],w[j],m[j]].append(j)
    both=[];flip=[];a=[];b=[]
    for group,loc in pairs.items():
        t,u=np.triu_indices(len(loc),1)
        l=np.asarray(loc)[t];r=np.asarray(loc)[u]
        keep=(d[l]!=d[r])&(goal[l]!=goal[r])
        if not keep.any():continue
        L=l[keep];R=r[keep]
        both.append((ok[L]&ok[R]).mean(0));flip.append((pred[L]!=pred[R]).mean(0))
        a.extend(L);b.extend(R)
    assert not np.array(both)[:,base].any()
    diffs=ok[:,k].astype(int)-ok[:,base]
    unique,s=np.unique(x[possible],return_inverse=True)
    advance=np.bincount(s.ravel(),weights=diffs[possible])
    matched=dict(groups=len(both),comparisons=len(a),positions=len(set(a+b)),both=np.mean(both,0),change=np.mean(flip,0),
        raw_both=(ok[a]&ok[b]).sum(0))
    return dict(methods=methods,primary=main,all=compare(p>=0),seen=compare(seen),possible=compare(possible),
        competing=compare(possible&multi),rare=compare(possible&~ok[:,base]),frequent=compare(ok[:,base]),matched=matched,
        gain=int((diffs>0).sum()),drop=int((diffs<0).sum()),improved_roots=int((advance>0).sum()),declined_roots=int((advance<0).sum()),roots=len(unique))
cpu,rows,files=audit()
before=ar(1759,'result');now=ar(1762,'decision')
for key in ('pos','group','peer'):assert np.array_equal(now[key],before[key])
m=ob(1762,'protocol')['methods']+['common','backoff']
val=np.column_stack([now['pred'],before['pred'][:,[0,9]]])
r=analysis(m,val,'joint',m[1:])
p,d,w0,tag,x,g,goal,i,G=inputs()
pred=val[i].copy();pred[i<0]=-1
ok=(pred==goal[:,None])&(goal>=0)[:,None]
nov=ar('946c','choice');held=nov['novel'][np.searchsorted(nov['test'],p)]
cover=np.isin(p,ar(1753,'sites')['pos'])
parts={}
for name,mask in [('old',cover),('new',~cover),('reserved',held),('seen',~held)]:
    parts[name]=dict(total=mask.sum(),eligible=(mask&(goal>=0)).sum(),hits=ok[mask].sum(0))
marg=np.maximum.reduceat(now['prob'],now['begin'])
detail=[]
for t in [0,.3,.5,.7,.9]:
    u=(i>=0)&(marg[i]>=t)
    detail.append(dict(threshold=t,n=u.sum(),correct=ok[u,0].sum()))
write('calibration',dict(stats=r,parts=parts,confidence=detail))
write('calibration_audit',dict(cpu=cpu,rows=rows,files=files,inputs={str(k):v for k,v in extra.items()}))
print(m,r['all'],parts,r['matched']['both'],detail)
