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
    jobs=[1830,1831,1832,1833,1834,1835,1836,1837,1838,1839,1840,1842,1843,1844,1845,1846,1847,1848,1849,1853,1854,1855,1856,1857,1858,1859,1860,1861,1862,1863,1864,1865,1866,1867]
    failed=[1830,1840,1849]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1833,1836,1837,1838,1839,1844,1845,1847,1848,1855,1856,1858,1859,1862,1863,1865,1866,1867]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1834,1839,1845,1848,1856,1859,1863,1866,1867]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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
sets=[1813,1827,1842,1853,1860]
first=[1834,1834,1845,1856,1863]
lex=ob(1096,'roots');v=set(lex)
def ok(w):return bool(re.fullmatch('[a-z]{3,15}',w))
def test(words,k):
    pred=ob(1834,k)
    assert len(pred['clean'])==len(words)
    return dict(n=len(words),types=len(set(words)),**{t:sum(a==b for a,b in zip(x,words))for t,x in pred.items()},
                accepted_shuffle=sum(bool(x) for x in pred['shuffled']))
words=[u.lower()for s in ob(1093,'dev_words')for u in s]
tags=[p for s in ob(1093,'dev_tags') for _,p in s]
td=set(ob(1093,'train_docs'));vd=ob(1093,'dev_docs')
train={u.lower()for s in ob(1093,'train_words')for u in s}
assert not td.intersection(vd)
split=ar(1096,'model')['train']
form=dict(held=test([x for x,h in zip(lex,split)if not h and ok(x)],'test'),
          prior_names=test([x for x in ob(1553,'keys')if ok(x)],'external'),
          web=test([x for x in words if x not in v and ok(x)],'web'),fit=ob(1831,'fit'))
h=ar(1836,'decisions');idx=h['ix']
taglist=ob(1094,'grammar')['tags']
y=np.array([tags[i].startswith('NNP') for i in idx])
decisions=np.column_stack([h['vote']>=.5,np.array([taglist[p].startswith('NNP')for p in h['tags']])])
def measures(g):
    res=[]
    for b in decisions.T:
        res.append(dict(n=int(g.sum()),positive=int(y[g].sum()),correct=int((b[g]==y[g]).sum()),
            tp=int((b&g&y).sum()),fp=int((b&g&~y).sum())))
    return res
unseen=np.array([words[k]not in train for k in idx])
doc=np.repeat(vd,np.diff(ar(1113,'dev')['o']))[idx]
distinct=np.unique(doc)
delta=(decisions[:,0]==y).astype(int)-(decisions[:,1]==y).astype(int)
p=np.asarray([[sum(delta[doc==d]),sum(doc==d)]for d in distinct])
resample=p[np.random.default_rng(1868).integers(len(p),size=(5000,len(p)))].sum(1)
web=dict(full=measures(np.ones_like(y)),no_train_spelling=measures(unseen),docs=len(distinct),
         bootstrap95=np.quantile(resample[:,0]/resample[:,1],[.025,.975]).tolist())
m=ar(1864,'eligibility')
web['additional']=dict(Counter(tags[k] for k in np.flatnonzero(m['after']&~m['before'])))
web['sensitive_novel']=dict(Counter(tags[k] for k in idx if m['after'][k] and not m['before'][k]))
data={};unique=set();allnames=set()
for s,d in zip(sets,first):
    guard()
    labels=ob(s,'labels');text=ob(s,'source')['sentences']
    assert all(' '.join(t)==a['original'] for t,a in zip(text,labels))
    event=[j for j,a in enumerate(labels)if a['kind']=='event']
    relation=[j for j,a in enumerate(labels)if a['kind']=='relation']
    control=[j for j,a in enumerate(labels)if a['kind']not in ('event','relation')]
    live=event+relation
    batch={labels[j]['actor']for j in live}
    if s>=1842:
        assert len(batch)==16 and not batch&(v|train|allnames)
        allnames.update(batch)
    def signature(a):return tuple(a.get(k)for k in ('actor','base','patient','quantity','negative','voice','day'))
    book={signature(labels[j]):labels[j]['original']for j in live}
    assert len(book)==len(live)
    unique.update(book.values())
    def stats(D):
        outputs=ob(D,'generated'+str(s))['intact']
        return dict(event=sum(outputs[j]==labels[j]['original']for j in event),
              relation=sum(outputs[j]==labels[j]['original']for j in relation),
              wrong=sum(bool(outputs[j]) and outputs[j]!=labels[j]['original']for j in live),
              false_accept=sum(bool(outputs[j])for j in control))
    p=ob(1866,'generated'+str(s));q=ar(1865,'packet'+str(s))
    assert np.array_equal(np.where(q['valid'])[0],sorted(live))
    assert all(q[k].dtype.kind in 'bif' and np.isfinite(q[k]).all() for k in q)
    def count(kind,edits):
        return sum(p[kind][j]==book[signature(dict(labels[j],**edits(labels[j])))] for j in live)
    x=dict(voice=count('voice',lambda a:dict(voice=1-a['voice'])),
           toggle=count('toggle',lambda a:dict(negative=not a['negative'])),
           time=count('time',lambda a:dict(day='today'if a['day']=='yesterday'else 'yesterday')))
    x['erasure_leaks']=[sum(bool(p['erase'+str(c)][j]) for j in live)for c in (3,5,6)]
    if 'number'in p:
        subset=[j for j in event if labels[j]['quantity']]
        x['number']=[sum(p['number'][j]==book[signature(dict(labels[j],quantity='two'if labels[j]['quantity']=='three'else 'three'))]for j in subset),len(subset)]
    if relation:
        r=ob(1866,'exchange'+str(s))
        x['reversed']=sum(r['reverse'][j]==book[signature(dict(labels[j],actor=labels[j]['patient'],patient=labels[j]['actor']))] for j in relation)
        x['repeat']=sum(r['repeat'][j]==' '.join(labels[j]['patient']if w==labels[j]['actor']else w for w in text[j]) for j in relation)
        assert q['names'][relation][:,[3,6]].all()
        x['max_cosine']=float(np.max((q['roles'][relation,3]*q['roles'][relation,6]).sum(1)))
        x['proper_pair_forms']=len(set(q['roles'][j,k].tobytes()for j in relation for k in (3,6)))
    data[str(s)]=dict(n_event=len(event),n_relation=len(relation),n_control=len(control),first=stats(d),final=stats(1866),intervention=x)
u=ob(1860,'source');l=ob(1860,'labels');raw=ar(1867,'trace');t=raw['trial'];lens=[]
for j,b in enumerate(u['docs']):
    assert len(b)==8192
    first,last=l[b[0]],l[b[-1]]
    assert not any(last['actor']in u['sentences'][i] for i in b[1:-1])
    lens.append(sum(len(l[i]['original'])+2 for i in b))
    state=1 if first['actor']==last['actor'] else 2 if first['patient']==last['actor'] else 0
    assert t[:,j,0].tolist()==[state,3-state if state else 0,0,0]
assert np.array_equal(raw['reversed'][::-1],t[0])
trace=dict(total=len(lens),correct=len(lens),positive=int((t[0,:,0]>0).sum()),min_bytes=min(lens),
    max_bytes=max(lens),max_mismatch=float(t[0,2::3,2].max()),peak_entities=int(t[:,:,1].max()),
    omit_nonempty=int((t[2,:,0]!=0).sum()),erase_nonempty=int((t[3,:,0]!=0).sum()))
scores=dict(panels=data,forms=form,context=web,documents=trace,unique_sentences=len(unique))
E=E/'verification'
E.mkdir(exist_ok=False)
write('scores',scores)
assert read(E/'scores.json')==read(E.parent/'scores.json')
write('trace',dict(rows=rows,inputs=hashes,extra={str(k):v for k,v in extra.items()}))
write('complete',dict(cpu=cpu,files={p.name:sha(p)for p in E.glob('*.json')},script=sha(__file__)))
print(cpu)
print(web['bootstrap95'],web['no_train_spelling'][0],form,trace,len(unique))
for key,g in data.items():print(key,g['intervention'])
