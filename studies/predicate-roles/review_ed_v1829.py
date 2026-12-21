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
E=Path('../outputs/FDT_PREDICATE_ROLES_20261221_evidence/')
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
    jobs=[1810,1811,1813,1814,1815,1816,1817,1818,1819,1821,1822,1823,1827,1824,1825,1826,1828]
    failed=[1819,1823]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1810,1811,1813,1815,1816,1817,1818,1819,1821,1822,1823,1827,1825,1826,1828]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1811,1816,1818,1822,1826,1828]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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


def check_events(labels_id,packet_id,generated_id):
    L=ob(labels_id,'labels')
    P=ar(packet_id,'packet')
    Z=ob(generated_id,'generated')
    if labels_id==1804:
        Z['before']=ob(1808,'generated')['packet_new']
        for q in L:q['kind']='event';q['group']=q['base']
    rows=[j for j,q in enumerate(L) if q['kind']=='event']
    controls=[j for j in range(len(L)) if j not in rows]
    assert len(rows)+len(controls)==len(set(q['original'] for q in L))
    assert all(len(seqs)==len(L)for k,seqs in Z.items() if k!='previous_panel')
    ix={(q['group'],q['day'],q['quantity'],q['negative'],q['voice']):q['original']for q in L if q['kind']=='event'}
    assert len(rows)==len(ix)
    def truth(j,key):
        q=L[j]
        return ix[q['group'],({'today':'yesterday','yesterday':'today'}[q['day']] if key=='time' else q['day']),
            ({'two':'three','three':'two','':''}[q['quantity']] if key=='amount' else q['quantity']),
            int(q['negative'])^(key=='toggle'),q['voice']^(key=='voice')]
    report={}
    lex=set(ob(1096,'roots'))
    for k,sent in Z.items():
        if k=='previous_panel':
            assert sent==[q['original'] for q in ob(1804,'labels')]
            continue
        if k=='actor':
            changed=[j for j in rows if P['valid'][j] and P['valid'][j-1] and L[j]['actor']!=L[j-1]['actor']]
            report[k]=dict(changed=len(changed),correct=sum(sent[j]==L[j]['original'].replace(L[j]['actor'],L[j-1]['actor'])for j in changed))
            continue
        if k.startswith('erase'):
            assert all(v is None for v in sent)
            report[k]=len(sent)
            continue
        def score(I):
            return dict(n=len(I),hit=sum(sent[j]==truth(j,k) for j in I),silent=sum(sent[j] is None for j in I))
        out=score(rows)
        out['false_accept']=sum(sent[j] is not None for j in controls)
        out['known']=score([j for j in rows if L[j]['actor']in lex])
        out['other']=score([j for j in rows if L[j]['actor'] not in lex])
        if k=='amount':out['changed']=score([j for j in rows if L[j]['quantity']])
        if k=='intact':
            out['by_root']={b:score([j for j in rows if L[j]['base']==b]) for b in sorted({L[j]['base'] for j in rows})}
        report[k]=out
    print(generated_id,{k:(y.get('hit'),y.get('silent'),y.get('false_accept'))if isinstance(y,dict) and 'n'in y else y for k,y in report.items()})
    return dict(events=len(rows),other=len(controls),report=report)
checkpoints={}
for i,j in [(1807,1810),(1815,1817)]:
    p=ar(i,'packet');q=ar(j,'packet')
    assert not np.any(p['valid']&~q['valid'])
    for k in p:assert np.array_equal(p[k][p['valid']],q[k][p['valid']])
    checkpoints[j]=dict(kept=p['valid'].sum(),gain=(~p['valid']&q['valid']).sum())
tests={k:check_events(i,j,k)for i,j,k in [(1804,1810,1811),(1813,1815,1816),(1813,1817,1818),(1827,1825,1826)]}
L=ob(1827,'labels');q=ar(1825,'packet')
assert not q['names'].any()
z=ar(1824,'states');u=ar(1828,'intervention');controls=ob(1828,'counterfactual')
G=defaultdict(dict)
overlap=set(i['original']for i in ob(1813,'labels'))&set(t['original'] for t in L)
assert not any(t['kind']=='event' and t['original'] in overlap for t in L)
for j,t in enumerate(L):
    if t['kind']=='event':G[t['original'].replace(t['actor'],'_')][t['actor']]=j
assert len(G)==144 and all(len(v)==4 for v in G.values())
same={};pairs=[(p['velmora'],p['zulvane']) for p in G.values()]
o=z['o']
for k in ['P','C','res','p','pw','g']:
    same[k]=sum(np.array_equal(z[k][o[i]:o[i+1]],z[k][o[j]:o[j+1]])for i,j in pairs)
same['full_packet']=sum(all(np.array_equal(v[i],v[j])for v in q.values()) for i,j in pairs)
assert same['full_packet']==144
offsets=set(u['changed'].tolist())
assert offsets<={i for ij in pairs for i in ij}
def target(j,field=None,actor=None):
    a=L[j];name=actor or a['actor']
    groups=G[a['original'].replace(a['actor'],'_')]
    b=L[groups[name]]
    return next(c['original']for c in L if c['kind']=='event' and c['group']==b['group']and c['day']==b['day']
      and c['quantity']==b['quantity'] and c['voice']==(b['voice']^(field=='voice'))and c['negative']==(b['negative']^(field=='neg')))
def get_name(t):
    names={L[i]['actor']for i in np.flatnonzero(q['valid'])if np.array_equal(q['roles'][i,3],t)}
    assert len(names)==1
    return next(iter(names))
names=list(map(get_name,u['actors']))
assert len(set(names))==2
counter={}
for name,items in controls.items():
    assert all(v==obase for j,(v,obase) in enumerate(zip(items,ob(1826,'generated')['intact']))if j not in offsets)
    if name in ('validity_only','replace0_no_verb'):counter[name]=sum(items[i] is None for i in offsets)
    else:
        tag=name.partition('_')[-1]
        counter[name]=sum(items[i]==target(i,tag,names[int(name[7])])for i in offsets)
assert len(offsets)==252 and set(counter.values())=={252}
print('collision',same,'partial',counter)
L=ob(1787,'labels');Y=ob(1733,'labels')
good=ar(1790,'prior')['good'];g=ar(1794,'geometry0');d=ar(1821,'choice');u=ar(1821,'winner')
base=ob(1796,'generated')['mode0_full'];t=ob(1822,'generated');lex=ob(1096,'roots')
readings=g['sense'][g['pos']]
assert np.array_equal(u['sense'],readings[u['idx']])
assert np.array_equal(g['words'][u['idx']],d['old'][good])
for i,j in enumerate(good):
    if i%64==0:guard()
    ix=np.flatnonzero(g['owner']==i)
    assert u['idx'][i]==ix[u['combined'][ix].argmax()]
    for field,edge in [('sense','edge'),('changed','swapped_edge')]:
        local=ix[readings[ix]==d[field][j]]
        assert d[edge][j]==(local[g['specific'][local].argmax()] if len(local) else -1)
    assert d['sense'][j^1]==d['changed'][j]
flags={}
for tag,v in [('old',base)]+list(t.items()):
    h=d['changed' if tag=='swap' else 'sense'][320:]
    word=np.array([bool(s) and b in q['accept']for s,b,q in zip(v['sent'][320:],v['base'][320:],L)])
    reading=np.array([s in q['meanings']for s,q in zip(h,L)])
    joint=word&reading
    flags[tag]=dict(english=word.sum(),joint=joint.sum(),pairs=(joint[::2]&joint[1::2]).sum(),
        silent=v['sent'][320:].count(None),previous=sum(x['target']==y for x,y in zip(Y,v['sent'])),previous_silent=v['sent'][:320].count(None))
assert all(x is None for x in t['empty']['sent'])
v=good>=320
summary=dict(aligned=u['aligned'][v].sum(),compatible=u['compatible'][v].sum(),valid=v.sum(),
    off_in_old=(~u['aligned'][~v]).sum(),old_compatibility_gap=(u['compatible']&~u['aligned']).sum(),
    picked_nonmatching_when_right=sum(q['meanings'] and d['sense'][j] in q['meanings']and not u['aligned'][i]for i,j in enumerate(good)if j>=320 for q in [L[j-320]]),
    scores=flags)
print('selection',summary)
cpu,logs,files=audit()
print(cpu)
E=E/'verification'
E.mkdir(exist_ok=False)
write('scores',dict(tests=tests,frozen=checkpoints,collision=same,actor_intervention=counter,intervened=len(offsets),overlap=len(overlap),lexical=summary))
write('trace',dict(rows=logs,inputs=files,extra={str(k):v for k,v in extra.items()}))
write('complete',dict(cpu=cpu,script=sha(__file__),files={str(f.name):sha(f)for f in E.glob('*.json')}))
