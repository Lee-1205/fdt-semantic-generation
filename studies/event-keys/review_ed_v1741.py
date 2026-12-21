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
E=Path('../outputs/FDT_EVENT_KEYS_20261221_evidence/')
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
    jobs=[1739,1740]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1739,1740]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1740]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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


cpu,rows,files=audit()
p=ar(1739,'scores');m=ob(1739,'protocol');labels=ob(1733,'labels');out=ob(1740,'output')['transferred']
lex=ob(1096,'roots')
y=np.array([u['choice']for u in labels]);idx=np.arange(len(y))
assert np.array_equal(p['roots'][p['J']],np.array([lex.index(k['object'])for k in labels]))
assert not p['X'][:,p['roots']].any()
g=ar(1732,'link')
mask=~np.isin(g['obj'],p['roots'])
assert mask.sum()==m['kept_pairs']and g['f'][mask].sum()==m['counts']
assert np.array_equal(p['I'][::2],p['I'][1::2])and np.all(y[::2]!=y[1::2])
assert np.array_equal(p['pred'][0,idx^1],p['pred'][3])
assert (np.sort(p['permutations'],axis=1)==np.arange(m['observed'])).all()
for j in range(0,999,50):
    guard()
    a=p['transfer'][p['permutations'][j:j+50][:,p['J']]]
    b=np.take_along_axis(a,p['I'][None],axis=2)
    z=b.argmax(2);z[b[:,:,0]==b[:,:,1]]=-1
    assert np.array_equal(z,p['control'][j:j+50])
stats={}
for j,name in enumerate(m['methods']):
    good=p['pred'][j]==y
    exact=np.array([u==v['target']for u,v in zip(out[j],labels)])
    assert not (exact&~good).any()
    stats[name]=dict(selected=good.sum(),both=good.reshape(-1,2).all(1).sum(),emitted=exact.sum(),paired=exact.reshape(-1,2).all(1).sum(),all_forms=exact.reshape(-1,8).all(1).sum(),abstained=(p['pred'][j]<0).sum(),per=exact.reshape(-1,32).sum(1))
marg=ar(1740,'margins')
samples=[[lex[k]for k in marg[key][153]]for key in ['project','raw']]
oracle=p['I'][idx,y]
weights=p['base']
rank=1+(weights>weights[idx,oracle,None]).sum(1)
assert (weights.argmax(1)==p['open_choice']).all()
truth=p['pred'][0]==y;others=p['control']==y
null={}
for name,u in [('selected',others.sum(1)),('both',others.reshape(999,-1,2).all(2).sum(1))]:
    val=stats['prior'][name]
    null[name]=dict(observed=val,mean=u.mean(),interval=np.quantile(u,[.025,.975]),p=(1+np.sum(u>=val))/1000)
report=dict(stats=stats,plan=m,permutation=null,open_top1=(p['open_choice']==oracle).sum(),open_top3=(rank<=3).sum(),
    open_classes=len(np.unique(p['open_choice'])),median_rank=np.median(rank),
    altered=int(np.sum(p['pred'][0]!=p['pred'][3])//2),sensitive=int(np.sum(p['pred'][0]!=ar(1736,'decision')['pred'][5])),
    margin=dict(ranking=samples,projection=marg['dot'][153],raw=marg['shadow'][153]))
write('strict',report);write('strict_audit',dict(cpu=cpu,rows=rows,files=files,inputs={str(k):v for k,v in extra.items()}))
print(report)
