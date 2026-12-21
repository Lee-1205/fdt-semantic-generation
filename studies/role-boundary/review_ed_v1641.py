"""Independent evaluation using stored outputs only."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1637 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<90 and shutil.disk_usage('.').free>82*2**30+513*2**20
A=Path('research/artifacts')
E=Path('../outputs/FDT_ROLE_BOUNDARY_20261221_evidence/')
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

def panel(source,enc,out):
    guard()
    s=ob(source,'source');t=ob(source,'labels')
    p=ar(enc,'new');audit=ar(enc,'new_audit')
    d=ob(out,'new_output');words=ob(out,'new_original_terms')
    assert not p['names'].any() and np.isfinite(p['roles']).all()
    assert set(p)=={'roles','detail','scope','names','style','valid','number','required','alternatives'}
    ids={tuple(row[:6]):i for i,row in enumerate(t)if row[0]!='scope'}
    assert len(ids)==sum(r[0]!='scope'for r in t)
    scope=[i for i,r in enumerate(t)if r[0]=='scope']
    a=[i for i in ids.values()]
    report=dict(total=len(a),controls=len(scope),control_emissions=sum(bool(d['original'][i])for i in scope),
        any_control=sum(any(v[i] for v in d.values())for i in scope),
        valid=int(p['valid'][a].sum()),masked=audit['masks'][a].sum(0) if 'masks' in audit else None,
        passive_no_marker=sum(bool(audit['no_by'][i]) for i in a if t[i][4]),
        emitted=sum(bool(d['original'][i])for i in a),words_checked=0)
    def partner(i,mode):
        key=list(t[i][:6])
        if mode=='number_intervene':key[3]=key[3]+2 if key[3]<4 else key[3]-2
        elif mode!='original':key[dict(negated=5,voice=4,swap=2,time_intervene=3)[mode]]^=1
        return ids[tuple(key)]
    for mode in ['original','negated','voice','swap','time_intervene','number_intervene']:
        if mode not in d:continue
        indices=[i for i in a if (mode!='swap'or t[i][0]=='people')and(mode!='number_intervene' or t[i][10])]
        report[mode]=dict(n=len(indices),hit=sum(d[mode][i]==' '.join(s[partner(i,mode)])for i in indices),
                         wrong=sum(bool(d[mode][i]) and d[mode][i]!=' '.join(s[partner(i,mode)])for i in indices))
    for field in ['drop_patient','drop_agent','drop_verb','drop_date']:
        assert not any(d[field])
    assert not any(d['drop_quantity'][i] for i in a if t[i][10])
    for i in a:
        if not p['valid'][i]:continue
        assert p['style'][i].tolist()==[0,2*t[i][4],t[i][5],int(bool(t[i][10]))]
        actor,verb,noun,attr,n,date=t[i][6:12]
        assert [words[i][j] for j in (3,5,6,9,0,8)]==[actor,verb,noun,attr,n,date],(i,words[i],t[i])
        report['words_checked']+=1
    if source==1600:
        methods=['frequency','local','aligned','core'][:audit['pred'].shape[-1]]
        report['terms']={}
        for col,name in enumerate(methods):
            terms=ob(out,'new_'+name+'_terms')
            pred=audit['pred'][:,1,col];noun=[i for i in a if t[i][0]=='noun']
            def different(k):
                pairs=[(i,partner(i,k))for i in noun if i<partner(i,k) and pred[i]>=0 and pred[partner(i,k)]>=0]
                return [len(pairs),sum(pred[i]!=pred[j]for i,j in pairs)]
            def good(i):return pred[i]>=0 and terms[i][6] in t[i][-1]
            pairs=[(i,partner(i,'swap'))for i in noun if t[i][2]==0]
            report['terms'][name]=dict(n=len(noun),covered=sum(pred[i]>=0 for i in noun),
                hit=sum(good(i)for i in noun),emitted=sum(bool(d[name][i])for i in noun),
                both=sum(good(i)and good(j) for i,j in pairs),pairs=len(pairs),
                polarity=different('negated'),voice=different('voice'))
    return report
def disjoint():
    older=set(sum(ob(1572,'source'),[]));info={}
    for k in (1600,1615,1622,1630,1637):
        t=ob(k,'labels');src=ob(k,'source')
        if k!=1600:
            names={r[6] for r in t if r[0]=='people'};heads={r[8]for r in t if r[0]=='noun'}
            assert not (names|heads)&older and len(names)==16
            info[k]=[len(names),len(heads)]
        older.update(sum(src,[]))
    return info
def audit():
    jobs=list(range(1637,1641))
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','scoring.json','output.json'))for k in plan['files'])
        if i in (1604,1610,1614,1618,1621,1625,1627,1633,1635,1640):
            assert not any(k.endswith(('source.json','panel.npz','states.npz','options.npz','new_audit.npz')) for k in plan['files'])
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
        seconds=sum(h['seconds']for h in reports),neural_updates=0),rows,hashes


tot,rows,hashes=audit()
assert sha('scripts/review_ed_v1636.py')==read(E/'verified.json')['script']
for k,v in read(E/'verified.json')['files'].items():assert sha(E/(k+'.json'))==v
result=panel(1637,1639,1640)
dis=disjoint()
assert result['control_emissions']==0
def numeric(prefix,a,b):
    f=Path('scripts/check_ed_v%d.py'%a).read_text('utf8').split(prefix)[1].split("assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan")[0]
    v=Path('scripts/check_ed_v%d.py'%b).read_text('utf8').split(prefix)[1].split("assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan")[0]
    assert f.replace('1631','1638').replace('1630','1637').replace('==192','==576')==v
numeric('from event_ed_v1115 import states',1631,1638)
numeric('from read_ed_v1102 import unit',1634,1639)
a=ob(1637,'source');t=ob(1637,'labels');d=ob(1640,'new_output')
assert len(set(map(tuple,a)))==len(a)
assert all(not d['original'][i] for i,r in enumerate(t) if r[0]=='scope')
subset=ar(1639,'new_audit')['masks']
print(result,dis)
assert np.all(subset[:,3]<=subset[:,7])
analysis=dict(disjoint=dis,results=result,cpu=tot,prior_changes=Counter(r[7] for i,r in enumerate(t)if r[0]!='scope'and subset[i,7]and not subset[i,3]))
write('prospective',dict(aggregates=analysis,jobs=rows,pins=hashes,inputs={str(k):v for k,v in extra.items()},script=sha(__file__)))
print(analysis['prior_changes'])
