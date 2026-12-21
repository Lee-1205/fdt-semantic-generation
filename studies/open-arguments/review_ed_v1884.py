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
    jobs=[1882,1883]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1882,1883]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1883]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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
E=E/'binding'
m=ob(1874,'map')['ix'];mapping={k:i for i,k in enumerate(m)}
x=ar(1882,'analysis');o=x['o']
prior=ar(1113,'dev')['o']
W=ob(1093,'dev_words');L=ob(1093,'dev_tags')
p=ob(1880,'generated')['intact'];terms=ob(1883,'terms')
take=np.flatnonzero(x['gate']);assert len(terms)==len(take)
idx={u:i for i,u in enumerate(take)}
H=ar(1114,'dev')['hits']
results=[];covered=set()
for k,a,b,c in H:
    if k not in mapping:continue
    j=mapping[k];site=np.array([a,b,c])-prior[k]
    head=site+o[j];at=head[1]
    assert min(site)>=0 and max(site)<o[j+1]-o[j]
    match=bool((x['head'][at]==head).all())
    detected=at in idx;word=detected and match
    base=[L[k][t][0].lower()for t in site]
    if word:
        output=terms[idx[at]]
        assert len(output)==3
        word=all(output) and output==base
    if match and detected:covered.add(j)
    results.append([1,match,detected,match and detected,word,p[j]is not None,
                match and detected and p[j]is None,word and p[j]is None,o[j+1]-o[j]])
results=np.array(results,'i')
assert len(results)==233
def score(v):
    t=v[:,:8].sum(0)
    return dict(zip('gold positions_given_verb detected both exact_lemmas emitted both_without_sentence lemma_without_sentence'.split(),t.tolist()))
report=dict(connected_sentences=len(covered),retained_without_sentence=sum(p[i]is None for i in covered),
    predicted=len(take),all=score(results),short=score(results[results[:,8]<7]),long=score(results[results[:,8]>=7]))
E.mkdir(exist_ok=False)
write('scores',report)
write('trace',dict(rows=rows,inputs=hashes,extra={str(k):v for k,v in extra.items()}))
write('complete',dict(cpu=cpu,files={p.name:sha(p)for p in E.glob('*.json')},script=sha(__file__)))
print(cpu,report)
