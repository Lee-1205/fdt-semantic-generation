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
    jobs=[1730,1731,1732,1733,1734,1735,1736,1737]
    failed=[1730,1731]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1735,1736,1737]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1737]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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
labels=ob(1733,'labels');src=ob(1733,'source');alts=ob(1733,'alternatives')
p=ar(1736,'decision');r=ob(1737,'output');m=ob(1736,'protocol');L=ob(1096,'roots')
bank=ar(1736,'basis')
assert not bank['X'][:,bank['excluded']].any()
print(m)
assert all(' '.join(s)==x['original'] for s,x in zip(src['sentences'],labels))
correct=np.asarray([x['choice']for x in labels])
assert np.array_equal(correct[::2],1-correct[1::2])
root=np.array([L.index(x['object'])for x in labels])
ok=p['mask'];mis=ok&(root!=p['roots'])
stats={};examples=[]
for j,name in enumerate(m['methods']):
    good=p['pred'][j]==correct
    exact=np.asarray([t==l['target'] for t,l in zip(r['transferred'][j],labels)])
    assert not (exact&~good).any()
    stats[name]=dict(selected=int(good.sum()),emitted=int(exact.sum()),pairs=int(exact.reshape(-1,2).all(1).sum()),
        complete=int(exact.reshape(-1,8).all(1).sum()),abstained=int((p['pred'][j]<0).sum()),per=exact.reshape(-1,32).sum(1))
    if name=='centered':
        for i in range(0,len(labels),32):
            examples.append([[labels[h]['original'],labels[h]['target'],r['transferred'][j][h]]for h in (i,i+1)])
orig=sum(val==x['original']for val,x in zip(r['original'],labels))
report=dict(total=len(labels),original=orig,actual_ok=int(ok.sum()),wrong_root=int(mis.sum()),missed_root_count=int(len(set(root)-set(bank['excluded']))),
    independent_groups=10,stats=stats,examples=examples,plan=m)
write('verbs',report)
write('verbs_audit',dict(cpu=cpu,rows=rows,files=files,inputs={str(k):v for k,v in extra.items()}))
print(cpu,orig,int(mis.sum()),report['missed_root_count'],stats)
for u in examples:print(u)
