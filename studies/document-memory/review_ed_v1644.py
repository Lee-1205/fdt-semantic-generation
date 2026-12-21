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
E=Path('../outputs/FDT_DOCUMENT_MEMORY_20261221_evidence/')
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
def natural(version):
    col,ref,rotate=5,1,7
    data=ob(900,'scoring')['test'];b=ar(1355,'boundaries');prev=ar('946c','choice')
    assert len(data)==len(b['o'])-1 and not set(b['doc'])&set(ar(1354,'boundaries')['doc'])
    lab={b['o'][i]+r:y for i,(_,tags,d,_)in enumerate(data) for r,y in tags}
    assert len(lab)==len(prev['test'])==28375 and set(lab)==set(prev['test'])
    use=np.array([lab[j]<26 for j in prev['test']])
    p=prev['test'][use];gold=prev['gold'][use];doc=b['doc'][np.searchsorted(b['o'],p,side='right')-1]
    assert len(p)==12960
    audit=ar(1571,'audit');bank=ar(1571,'bank');q=ar(version,'natural')
    hist=np.full(len(q['group']),-1);hist[q['pos']]=q['depth'];depth=hist[p];
    o=bank['o'];group=q['group'][p];size=np.diff(o)
    valid=bank['valid'];seen=group>=0
    base=q['full'][p];alt=q['alternative'][p]
    assert np.array_equal(seen,base[:,0]>=0)
    def stats(pred,eligible):
        h=audit['h'];ok=(pred>=0)&(h[pred]==gold[:,None])
        assert not np.any(ok[~seen])
        active=(pred[:,0]>=0);assert np.all(active[:,None]==(pred>=0))
        assert (pred[active]>=o[group[active],None]).all() and (pred[active]<o[group[active]+1,None]).all()
        assert eligible[pred[active]].all()
        k=np.where(seen,np.bincount(np.repeat(np.arange(len(size)),size),weights=eligible)[group],0)
        supported=set(zip(np.repeat(np.arange(len(size)),size)[eligible],h[eligible]))
        feasible=np.array([(g,t)in supported for g,t in zip(group,gold)])
        assert not ok[~feasible].any()
        def score(sel):
            u,inv,cnt=np.unique(doc[sel],return_inverse=True,return_counts=True)
            hits=np.zeros((len(u),ok.shape[1]),int);np.add.at(hits,inv.ravel(),ok[sel])
            idx=np.random.default_rng(1576).integers(0,len(u),(3000,len(u)))
            def ci(other):
                delta=(hits[:,col]-hits[:,other])[idx].sum(1)/cnt[idx].sum(1)
                return np.quantile(delta,[.025,.975])
            return dict(n=sel.sum(),docs=len(u),ceiling=feasible[sel].sum(),hits=ok[sel].sum(0),
                delta_doc95_freq=ci(0),delta_doc95_local=ci(ref),delta_doc95_otherdoc=ci(rotate),delta_doc95_nohist=ci(6),delta_doc95_sent=ci(2),delta_doc95_last=ci(4),flip=((pred[:,col]!=pred[:,0])&sel).sum(),
                rescue=[(ok[:,col]&~ok[:,j]&sel).sum()for j in range(pred.shape[1])],damage=[(~ok[:,col]&ok[:,j]&sel).sum()for j in range(pred.shape[1])])
        # Same predicted root, spelling and inflection, different documents and distinct gold senses.
        groups=defaultdict(list)
        u=ar(1100,'dev_audit')['surface'][p];mark=ar(1100,'dev')['mark'][p]
        for i in np.flatnonzero((k>1)&(gold>=0)):groups[group[i],u[i],mark[i]].append(i)
        paired=[];pairs=0;paired_unique=[];paired_feasible=[]
        for ids in groups.values():
            left,right=np.triu_indices(len(ids),1);a=np.array(ids)[left];d=np.array(ids)[right]
            keep=(doc[a]!=doc[d])&(gold[a]!=gold[d])
            if not keep.any():continue
            x,y=a[keep],d[keep]
            both=ok[x]&ok[y];pairs+=len(x);paired.append(both.mean(0))
            change=pred[x]!=pred[y];paired_unique.append(change.mean(0))
            assert not both[:,0].any()
            fit=feasible[x]&feasible[y]
            if fit.any():paired_feasible.append(both[fit].mean(0))
        return dict(all=score(np.ones(len(p),bool)),applicable=score(active),multi=score(k>1),
            depth=[score(active&(np.searchsorted([0,3,16,64],depth)==x)) for x in range(5)],groups=len(paired),pairs=pairs,paired=np.mean(paired,0),changed=np.mean(paired_unique,0),
            possible_groups=len(paired_feasible),paired_supported=np.mean(paired_feasible,0))
    return dict(methods=ob(version,'protocol')['methods'],documents=len(set(doc)),mapped=(gold>=0).sum(),
            full=stats(base,np.ones(len(valid),bool)),alternative=stats(alt,valid))

def audit():
    jobs=[1642,1643]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','scoring.json','output.json'))for k in plan['files'])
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


guard()
E.mkdir(exist_ok=False)
cpu,rows,hashes=audit()
prev=ar(1577,'natural');now=ar(1643,'natural')
for k in ('full','alternative'):
    assert np.array_equal(prev[k][:,0],now[k][:,0])
    print('local comparison w V1577',k,(prev[k][:,4]!=now[k][:,1]).sum())
z=ar(1355,'boundaries');i=now['pos'];d=now['donor']
s=np.searchsorted(z['o'],np.arange(len(now['group'])),side='right')-1
assert np.all(z['doc'][s[i]]!=z['doc'][s[d]]) and np.array_equal(i,np.sort(d))
assert np.array_equal(i,np.where(now['group']>=0)[0])
result=natural(1643)
write('scores',result)
write('verification',dict(jobs=rows,verified_inputs=hashes,scoring={str(k):v for k,v in extra.items()}))
write('verified',dict(script=sha(__file__),files={k:sha(E/(k+'.json'))for k in ('scores','verification')},cpu=cpu))
print(cpu)
print(result['methods'])
for k in ('full','alternative'):
    t=result[k]
    print(k,t['all'],t['groups'],t['pairs'],np.round(t['paired'],4))
    print([r['hits'][:8].tolist()for r in t['depth']])
