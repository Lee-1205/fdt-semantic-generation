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
def audit():
    jobs=[1642,1643,1645,1646,1647,1648,1650,1652,1653,1655,1656,1657,1658,1659,1661,1662,1663,1664,1665,1667,1668,1670,1671,1672,1673,1674,1675,1676,1678]
    failed=[1650]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in (1647,1648,1652,1653,1657,1658,1659,1663,1664,1665,1667,1668,1672,1673,1674,1675,1676):
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in (1648,1653,1659,1665,1668,1674,1676):assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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

def web(name):
    split='dev'if name=='dev'else 'train'
    data=Path('research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-'+split+'.conllu')
    assert sha(data)==('de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12' if split=='dev'else '6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c')
    p,t=(1093,'dev_') if split=='dev'else (1121,'')
    docs=ob(p,t+'docs');words=ob(p,t+'words')
    rows=[];ofs=[0];gold=[];W=[]
    for block in data.read_text(encoding='utf8').split('\n\n'):
        s=len(rows)
        if s==len(words):break
        if not block.strip():continue
        doc=re.search('^# sent_id = (.+)$',block,re.M)[1].rsplit('-',1)[0]
        b=[r.split('\t')for r in block.splitlines()if r.split('\t')[0].isdigit()]
        if doc!=docs[s] or [r[1]for r in b]!=words[s]:continue
        if s%128==0:guard()
        rows.append(b);o=ofs[-1];ofs.append(o+len(b));W.extend([r[1].lower()for r in b])
        for j,r in enumerate(b):
            if r[3]!='VERB':continue
            a,c=([o+i for i,q in enumerate(b)if q[6]==r[0]and q[7]==rel]for rel in ['nsubj','obj'])
            if len(a)==len(c)==1:gold.append([s,a[0],o+j,c[0]])
    assert len(rows)==len(words) and np.array_equal(gold,ar(1124,name)['h'])

    r=ar(1678,name);q=r['roles'];assert np.array_equal(r['o'],ofs)
    hits=[]
    for i,row in enumerate(rows):
        root,=[x for x in row if x[6]=='0']
        cand=[k for k,x in enumerate(row) if x[7]=='nsubj' and x[6]==root[0]]
        if len(cand)!=1:continue
        target=ofs[i]+cand[0]
        nested=sum(x[7]=='nsubj' for x in row)>1
        ccomp=any(x[7]=='ccomp'and x[6]==root[0] for x in row)
        hits.append([i,q[i,1]==target,q[i,0]==target,nested,ccomp,len(row)>32,docs[i]])
    def count(items):
        z=np.array([r[1:3]for r in items],int);p,inv=np.unique([r[6]for r in items],return_inverse=True)
        x=np.zeros((len(p),3),'i');np.add.at(x,inv.ravel(),np.column_stack([z,np.ones(len(z),'i')]))
        draw=np.random.default_rng(1679).integers(0,len(x),(3000,len(x)))
        C=x[draw].sum(1)
        return dict(n=len(z),docs=len(x),old=z[:,0].sum(),linked=z[:,1].sum(),rescue=(z[:,1]>z[:,0]).sum(),damage=(z[:,1]<z[:,0]).sum(),
            change=np.quantile((C[:,1]-C[:,0])/C[:,2],[.025,.975]))
    return dict(split=split,input=len(rows),all=count(hits),single=count([x for x in hits if not x[3]]),nested=count([x for x in hits if x[3]]),
            complement=count([x for x in hits if x[4]]),long=count([x for x in hits if x[5]]),source_sha=sha(data))
cpu,rows,hashes=audit()
for name in ['verified','verified_all','decision','decision2','summary']:
    x=read(E/(name+'.json'))
    for k,h in x['files'].items():assert sha(E/(k+'.json'))==h
prior=read(E/'summary.json')
assert sha('scripts/review_ed_v1677.py')==prior['script']
scores={k:web(k) for k in ['dev','transfer']}
for k,v in scores.items():print(k,v)
print(cpu)
E=E/'finish'
E.mkdir(exist_ok=False)
write('web',scores)
write('complete',dict(script=sha(__file__),cpu=cpu,verified_inputs=hashes,rows=rows,read={str(k):v for k,v in extra.items()},web=sha(E/'web.json'),
   files={x.name:sha(x)for x in E.parent.glob('*.json')}))
