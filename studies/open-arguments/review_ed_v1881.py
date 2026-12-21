"""Independent evaluation using stored outputs only."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1799 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<45 and shutil.disk_usage('.').free>82*2**30+513*2**20
A=Path('research/artifacts')
E=Path('../outputs/FDT_OPEN_ARGUMENTS_20261221_evidence/')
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
    jobs=[1874,1875,1876,1877,1878,1879,1880]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1876,1877,1878,1879,1880]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1877,1879,1880]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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


cpu,rows,hashes=audit()
E=E/'web'
W=ob(1093,'dev_words');m=ob(1874,'map')['ix'];s=ob(1874,'source')['sentences']
assert m==[i for i,x in enumerate(W)if 4<=len(x)<=20 and x[-1]=='.'] and s==[W[i][:-1]for i in m]
tags=ob(1093,'dev_tags')
expected=[' '.join(t).lower()for t in s]
hits=ar(1114,'dev')['hits']
triples=set(hits[:,0]).intersection(m)
def stats(p):
    return dict(accepted=sum(bool(x)for x in p),normalized=sum(x==t for x,t in zip(p,expected)),
        verbal=sum(x==t and m[j] in triples for j,(x,t)in enumerate(zip(p,expected))))
base=ob(1877,'generated1874')['intact']
initial=ob(1879,'generated')
post=ob(1880,'generated')
assert not any(x for k in ('erase3','erase5','erase6')for x in post[k])
diff=[i for i,x in enumerate(initial['intact'])if x!=post['intact'][i]]
assert diff==[206]
assert [i for i,x in enumerate(initial['intact'])if x and x==initial['toggle'][i]]==[174]
checks=[i for i,x in enumerate(post['intact'])if x]
def flip(x):
    y=x.split()
    if 'not'in y:y.remove('not')
    elif y[1]in ('am','is','are','was','were','have','has','will'):y.insert(2,'not')
    elif y[1]=='had':y[1:2]=['did','not','have']
    elif y[1].endswith('s'):y[1:2]=['does','not',y[1][:-1]]
    else:y[1:1]=['do','not']
    return ' '.join(y)
assert all(post['toggle'][i]==flip(expected[i])for i in checks)
def widths(lo,hi):
    take=[j for j,u in enumerate(s)if lo<=len(u)<=hi]
    return [len(take),sum(bool(post['intact'][j]) for j in take)]
report=dict(panel=len(m),unique=len(set(expected)),subjects_objects=len(triples),
    original=stats(base),before=stats(initial['intact']),after=stats(post['intact']),
    erased=0,flips=len(checks),widths=[widths(a,b)for a,b in [(3,4),(5,6),(7,10),(11,19)]])
E.mkdir(exist_ok=False)
write('scores',report)
write('trace',dict(rows=rows,inputs=hashes,extra={str(k):v for k,v in extra.items()}))
write('complete',dict(cpu=cpu,files={p.name:sha(p)for p in E.glob('*.json')},script=sha(__file__)))
print(cpu,report)
