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
    jobs=[1727,1728]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1727,1728]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1728]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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


def score(si,ei,ri,di):
    guard()
    source=ob(si,'source');labels=ob(si,'labels');docs=source['docs']
    before=ob(di,'before')
    paths=ob(ri,'protocol')['paths'];audit=ar(ri,'audit')
    terms=ob(di,'terms');answers=ob(di,'output')
    A=ar(ei,'panel');g=ob(1094,'grammar');rels=ob(1144,'classes')['rel']
    def sentence(j):return ' '.join(source['sentences'][j])
    def active(e,flip=0,swap=False):
        a,v,p=e['actor'],('did not '+e['base'] if e['negative']^flip else e['past']),e['patient']
        if swap:a,p=p,a
        return ' '.join([a,v,p,e['time']])
    def text(e):
        if not e['voice']:return active(e)
        return e['patient']+(' were ' if e['patient'].startswith('the ') else ' was ')+('not 'if e['negative'] else '')+e['part']+' by '+e['actor']+' '+e['time']
    def key(e):return [e[k]for k in ('actor','base','time','negative')]
    Q=len(source['queries']);assert Q==len(labels['queries'])==len(terms)==audit['take'].shape[1]
    for d,doc in enumerate(docs):
        for e in labels['events'][d]:
            assert text(e)==sentence(doc[e['pos']])
    probe=defaultdict(Counter);altpairs=defaultdict(list);observed=[]
    stats=defaultdict(Counter);pairs=defaultdict(list);bad=[];examples=[];unique=set()
    for j,((d,q),label) in enumerate(zip(source['queries'],labels['queries'])):
        doc=docs[d];events=labels['events'][d];query=sentence(q);a,v,t,n=label['key']
        if label['kind'] in ('related','unrelated'):
            assert v not in query.split()
            e,=[u for u in events if key(u)==label['key']]
            slot=audit['take'][4,j];val=answers['canonical'][4*Q+j]
            for h,name in enumerate(paths):
                v1=answers['canonical'][h*Q+j];k1=audit['take'][h,j]
                if name=='reverse':
                    e,=[u for u in events if key(u)==[a,v,t,n^1]]
                u=probe[label['kind']+'_'+name];u.update(total=1,slot=int(k1==e['pos']),text=int(v1==active(e)),silence=int(not v1))
                if label['kind']=='related':
                    altpairs[(name,label['group'],tuple(label['key']))].append(int(k1==e['pos']and v1==active(e)))
            e,=[u for u in events if key(u)==label['key']]
            if label['kind']=='related':
                info=dict(total=1,slot=int(slot==e['pos']),correct=int(val==active(e)),direct=int(answers['direct'][4*Q+j]==text(e)),
                          negated=int(answers['negative'][j]==active(e,1)),silence=int(not val))
                if ' 'not in e['patient']:info.update(swap=int(answers['swap'][j]==active(e,swap=True)),people=1)
                stats[label['kind']].update(info);stats['alt'+str(label['group'])].update(info)
                if len(observed)==label['group']:
                    observed.append(dict(group=label['group'],query=query,target=active(e),emitted=val,first=answers['canonical'][Q+j],
                        candidates=[events[[u['pos']for u in events].index(pos)]['base']for pos in audit['cand'][j]if pos>=0],
                        sim=audit['trace'][j].tolist()))
            else:stats['unrelated'].update(total=1,silence=int(not val))
            continue
        assert ('did '+a+' '+('not 'if n else '')+v) in query and t in query.split()
        match=[e for e in events if key(e)==label['key']]
        if label['kind']=='contradiction':
            one,=match;opposite,=[u for u in events if key(u)==[a,v,t,n^1]]
            assert one['patient']==opposite['patient']
            stats['opposed'].update(total=1,unprotected=int(answers['canonical'][j]!=None),
                blocked=int(audit['blocked'][4,j]),silent=int(answers['canonical'][4*Q+j]is None))
            continue
        assert ['missing','one','conflict'][len(match)]==label['kind']
        val=answers['canonical'][4*Q+j];source_out=answers['direct'][4*Q+j]
        if len(match)!=1:
            stats[label['kind']].update(total=1,abstain=int(val is None),cardinality=int(audit['counts'][4,j]==len(match)))
            continue
        e=match[0];pos=e['pos'];sid=doc[pos];requested=active(e);unique.add(sid)
        row=dict(total=1,correct=0)
        prev=before[j+4*Q]
        row['before_d']=int(prev==text(e))
        row['lost']=int(prev==text(e) and source_out!=prev)
        for h,name in enumerate(paths):
            alternative=[a,v,t,n]
            if name in ('reverse_neg','reverse'):alternative[-1]^=1
            if name=='other_day':alternative[2]='today'if t=='yesterday'else 'yesterday'
            target,=[u for u in events if key(u)==alternative]
            choice=audit['take'][h,j];value=answers['canonical'][h*Q+j]
            row[name+'_slot']=int(choice==target['pos'])
            row[name+'_text']=int(value==active(target))
        row.update(correct=int(requested==val and row[paths[4]+'_slot']),original=int(source_out==text(e)),
            negative=int(answers['negative'][j]==active(e,1)),invalid=int(not audit['active'][audit['routed'][d*len(doc)+pos]]),
            wrong_slot=int(audit['take'][4,j]>=0 and not row[paths[4]+'_slot']),silence=int(val is None))
        if ' 'not in e['patient']:row['swap']=int(answers['swap'][j]==active(e,swap=True));row['people']=1
        for mode in ('drop_patient','drop_time','drop_verb','drop_subject'):
            assert answers[mode][j] is None
        if ' ' in e['patient']:assert answers['drop_quantity'][j] is None
        for k in ('one','active' if not e['voice'] else 'passive','negated' if n else 'affirmative',
                'names' if 'people' in row else 'items','near64' if pos>=len(doc)-64 else 'far','g'+str(label['group'])):stats[k].update(row)
        pairs[label['group'],tuple(label['key'])].append((requested,val,row['correct'],query,pos))
        if not row['correct'] or not row['original'] or not row['negative'] or row.get('swap')==0:
            l,r=A['o'][sid:sid+2]
            tags=[g['tags'][k] for k in A['g'][l:r]];tags2=[rels[k]for k in A['F'][l:r,2:53].argmax(1)]
            bad.append(dict(j=j,sid=sid,source=text(e),wanted=requested,got=val,direct=source_out,inverse=answers['negative'][j],exchange=answers['swap'][j],
                cause='frame' if row['invalid'] else 'selection'if not row[paths[4]+'_slot'] else 'wording',terms=terms[j],pos=tags,rel=tags2))
    for k,(a,b) in pairs.items():
        assert a[0]!=b[0]and a[3]==b[3]and a[4]!=b[4]
        stats['both'].update(total=1,both=a[2]*b[2],changed=int(a[1]!=b[1]and a[1]!=None and b[1]!=None))
        if k[0] in (0,8)and k[1][-1]and a[2]*b[2]and len(examples)<8:examples.append([a,b])
    for (method,g,q),two in altpairs.items():
        assert len(two)==2
        probe['related_'+method].update(both=two[0]*two[1])
    return dict(probes=probe,observed=observed,scores=stats,errors=bad,examples=examples,unique=len(unique),query_count=Q)
def spelling(si,ri,di):
    s=ob(si,'source');b=ob(si,'labels');a=ar(ri,'audit');D=ob(di,'output');Q=len(s['queries'])
    def norm(t):
        return (t or '').replace(' cancelled ',' canceled ')
    same=Counter();syn=defaultdict(Counter);fail=[]
    for j,((d,q),label)in enumerate(zip(s['queries'],b['queries'])):
        if label['kind'] not in ('one','related','unrelated'):continue
        u,v,t,n=label['key']
        e,=[i for i in b['events'][d]if [i[k]for k in ('actor','base','time','negative')]==[u,v,t,n]]
        def active(n):return ' '.join((u,'did not '+v if n else e['past'],e['patient'],t))
        sent=' '.join(s['sentences'][s['docs'][d][e['pos']]])
        if label['kind']=='one':
            k=j+4*Q
            same.update(total=1,canon=int(norm(D['canonical'][k])==active(n)),source=int(norm(D['direct'][k])==sent),
                neg=int(norm(D['negative'][j])==active(1-n)),slot=int(a['take'][4,j]==e['pos']))
        else:
            for h,name in enumerate(ob(ri,'protocol')['paths'][:6]):
                idx=h*Q+j;out=D['canonical'][idx];yes=int(a['take'][h,j]==e['pos'] and norm(out)==active(n))
                stat=syn[label['kind']+str(n)+'_'+name]
                stat.update(total=1,correct=yes if label['kind']=='related'else int(not out),silent=int(not out),false=int(bool(out)and(label['kind']=='unrelated'or not yes)))
                if h==4 and bool(out) and (label['kind']=='unrelated' or not yes):
                    fail.append(dict(query=' '.join(s['sentences'][q]),output=out))
    return dict(spelling=same,sign=syn,false=fail)
cpu,rows,files=audit()
out=score(1722,1723,1727,1728);controls=spelling(1722,1727,1728)
src=ob(1722,'source');labels=ob(1722,'labels')
for j,evs in enumerate(labels['events']):
    c=sum(any(all(u[k]==v[k]for k in ('actor','base','time','patient'))and u['negative']!=v['negative']for v in evs)for u in evs)
    assert c==2*int(j%4==3)
lens=[sum(len(src['sentences'][i]) for i in d)for d in src['docs']]
out['lengths']=[min(lens),max(lens)]
out['morph']=ob(1728,'morph');out['repairs']=ob(1727,'repairs');print(out['morph'],out['repairs'][:10])
write('fixed',out);write('fixed_limits',controls);write('fixed_audit',dict(cpu=cpu,rows=rows,files=files,inputs={str(p):v for p,v in extra.items()}))
print(out['lengths'],len(out['errors']),len(controls['false']))
for key in ['one','related','unrelated','both','opposed','missing','conflict','far']:print(key,dict(out['scores'][key]))
print({k:dict(v)for k,v in out['probes'].items()if k.startswith('related')})
