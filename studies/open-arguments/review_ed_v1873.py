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
    jobs=[1870,1871,1872]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1871,1872]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1872]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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
E=E/'stability'
def check(s):
    guard()
    q=ar(1871,'packet'+str(s));old=ar(1865,'packet'+str(s))
    y=ob(s,'labels')
    a=ob(1866,'generated'+str(s));b=ob(1872,'generated'+str(s))
    m=ar(1871,'available'+str(s))['masks']
    ok=np.array([t['kind']in ('relation','event') for t in y])
    assert np.array_equal(ok,m[0]) and not m[:,~ok].any()
    assert all(a[k]==b[k]for k in a if k!='newactor')
    assert all(t== (h['original']if valid else None) for h,t,valid in zip(y,b['intact'],ok))
    for k in q:
        if k!='roles':assert np.array_equal(q[k],old[k])
    assert np.array_equal(q['roles'][~q['names']],old['roles'][~q['names']])
    if s>=1842:assert ob(1866,'exchange'+str(s))==ob(1872,'exchange'+str(s))
    # Derive the rotation schedule solely from inferred role vectors, then
    # independently identify the donor name using the actor annotations.
    use=q['names'][:,3]
    before={};after={}
    for mat,table in [(q,after),(old,before)]:
        for j in np.flatnonzero(use):
            t=mat['roles'][j,3].tobytes()
            assert table.setdefault(t,y[j]['actor'])==y[j]['actor']
    assert len(after)==len(set(after.values()))
    change=0
    if len(after)>1:
        R=q['roles'][:,3]
        unique=np.array(sorted(set(map(tuple,R[use]))),'f')
        rot={tuple(x):after[u.tobytes()]for x,u in zip(unique,np.roll(unique,-1,axis=0))}
        for j in np.flatnonzero(use):
            actor=rot[tuple(R[j])]
            assert y[j]['actor']!=actor
            exp=[actor if x==y[j]['actor'] else x for x in y[j]['original'].split()]
            assert b['newactor'][j]==' '.join(exp)
            change+=int(a['newactor'][j]!=b['newactor'][j])
    return dict(n=int(ok.sum()),availability=m.sum(1),extra_vectors=len(before)-len(after),
        actors=len(after),exchanged=int(use.sum()) if len(after)>1 else 0,changed_rotation=change)
scores={str(s):check(s)for s in (1813,1827,1842,1853,1860)}
scores['form']=ob(1870,'checks')
E.mkdir(exist_ok=False)
write('scores',scores)
write('trace',dict(rows=rows,inputs=hashes,extra={str(k):v for k,v in extra.items()}))
write('complete',dict(cpu=cpu,files={p.name:sha(p)for p in E.glob('*.json')},script=sha(__file__)))
print(cpu,scores)
