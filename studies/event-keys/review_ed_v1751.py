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
    jobs=[1685,1686,1687,1688,1690,1691,1693,1694,1695,1696,1698,1699,1700,1702,1703,1705,1706,1707,1708,1710,1711,1712,1713,1715,1718,1719,1720,1722,1723,1724,1725,1727,1728,1730,1731,1732,1733,1734,1735,1736,1737,1739,1740,1742,1743,1744,1745,1746,1747,1748,1749,1750]
    failed=[1715,1730,1731]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1685,1687,1688,1690,1691,1693,1695,1696,1698,1699,1700,1702,1703,1705,1706,1707,1708,1710,1712,1713,1715,1718,1719,1720,1722,1724,1725,1727,1728,1730,1731,1732,1733,1735,1736,1737,1739,1740,1742,1743,1744,1745,1746,1747,1748,1749,1750]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1688,1691,1696,1700,1708,1713,1720,1725,1728,1737,1740,1744,1747,1750]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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
pre=E
E=E/'finish'
assert not E.exists()
assert all(not any(k.endswith(('pool.npz','alternatives.json','labels.json','source.json'))for k in ob(i,'proposal')['files']) for i in range(1745,1751))
cpu['adaptive_range']=[fun(ob(i,'cpu_preflight_owned/final_status')['memory']['adaptive_private_bytes'] for i in rows)for fun in (min,max)]
lex=ob(1096,'roots');labels=ob(1733,'labels')
p=ar(1739,'scores');y=np.array([u['choice']for u in labels]);ix=np.arange(len(y))
goal=p['candidate'][p['I'][ix,y]]
assert all(lex[j]==ob0[q]for j,ob0,q in zip(goal,np.repeat(ob(1733,'alternatives'),2,axis=0),y))
new=ob(1744,'output');before=ob(1740,'output')
sents=[x['target'] for x in labels];src=[x['original'] for x in labels]
def metric(v,correct):
    exact=np.array([u==g for u,g in zip(v,sents)])
    assert len(exact)==320 and not (exact&~correct).any()
    return dict(choice=correct.sum(),emitted=exact.sum(),both=exact.reshape(-1,2).all(1).sum(),
        groups=exact.reshape(-1,8).all(1).sum(),silent=v.count(None))
two={}
for j,k in enumerate(ob(1739,'protocol')['methods']):
    two[k]=metric(new['transferred'][j],p['pred'][j]==y)
    assert all(a is None or a==b for a,b in zip(before['transferred'][j],new['transferred'][j]))
old=ob(1737,'output')['original']
assert new['original']==src and sum(a==b for a,b in zip(old,src))==316
gate={}
for i in [1742,1743]:
    d=ar(i,'gates')
    gate[i]={}
    for k in ['clean','noise','blended','additional']:
        if k not in d:continue
        yes=d['included']if k=='additional'else np.ones(len(lex),bool)
        summary=[]
        for val in d[k]:
            item=dict(total=yes.sum(),accepted=((val>=0)&yes).sum())
            if k in ('clean','noise'):item['right']=((val==np.arange(len(lex)))&yes).sum()
            summary.append(item)
        gate[i][k]=summary
stats={};evals={}
ref=ar(1528,'vectors')['residual']
roles=ar(1735,'packet')['roles']
idx={u.tobytes():i for i,u in enumerate(ref)}
verb=np.array([idx[k.tobytes()]for k in roles[:,5]])
assert len(set(verb))==10
d=ar(1705,'checking');sets=defaultdict(set)
for v,j in zip(d['f'],d['h']):sets[v].add(j)
in_scope=np.array([bool(sets[u]&sets[g])for u,g in zip(verb,goal)])
for i,name in [(1745,'small'),(1745,'large'),(1748,'large')]:
    guard()
    h=ar(i,name);results=ob(i+2,name);packets=ar(i+1,name)
    assert list(results)==ob(i,'contract')['methods']
    assert np.isin(goal,h['pool']).all()
    key=str(i)+'_'+name
    stats[key]={}
    for code,r in results.items():
        win=h[code][:,0]
        assert not (win==verb).any()
        assert np.array_equal(packets[code],np.where((win>=0)[:,None],ref[np.maximum(win,0)],0))
        good=win==goal
        acc=metric(r,good)
        if code in ('sense_joint','sense_prior','sense_object','sense_cross'):
            assert not (good&~in_scope).any()
        acc.update(top3=(h[code][:,:3]==goal[:,None]).any(1).sum(),top10=(h[code]==goal[:,None]).any(1).sum(),diversity=len(set(win)))
        stats[key][code]=acc
    evals[key]=results
details=[dict(source=src[j],designated=sents[j],prior=evals['1745_large']['prior_joint'][j],
    overlaps=evals['1748_large']['sense_joint'][j],patient=evals['1748_large']['sense_object'][j],allowed=in_scope[j]) for j in range(320)if j%8<2]
assert len(details)==80
report=dict(gates=gate,restricted=two,source=[316,320],all_candidates=stats,
    common=in_scope.sum(),eligible=np.unique(ar(1748,'large')['size']),panel=len(sents),
    same_verbs=len(set(verb)),large=ob(1748,'contract')['large'])
assert read(pre/'fixed.json')['scores']['both']['both']==128
assert read(pre/'strict.json')['open_top1']==stats['1745_small']['object_only']['choice']
E.mkdir()
write('trace',dict(rows=rows,inputs=files,extra={str(k):v for k,v in extra.items()}))
write('details',details)
write('interpretation',report)
write('complete',dict(cpu=cpu,script=sha(__file__),files={str(f.relative_to(pre)):sha(f) for f in list(pre.glob('*.json'))+list(E.glob('*.json'))}))
print(cpu,report['common'],two)
for k,s in stats.items():print(k,[(t,int(z['emitted']),int(z['both']),int(z['top10'])) for t,z in s.items()])
