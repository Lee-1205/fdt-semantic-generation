"""Independent evaluation using stored outputs only."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1605 import Watch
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

def contrast():
    g=ar(1629,'comparisons');x=g['scores']
    t=ob(1629,'protocol');assert t['words']==x.shape[1]==253
    a,b,c=g['triples']
    r=ob(1096,'roots');v=ob(900,'keys');z=ar(900,'split')
    ix={w:i for i,w in enumerate(v['vocab'])}
    fine=z['ix'][[ix.get(w,1)for w in r],0]
    broad=z['parent'][fine]
    with np.load(path(1096,'model.npz'))as q:
        assert not q['train'][a].any() and q['train'][b].all() and q['train'][c].all()
        assert np.all(np.floor(np.log2(q['counts'][b]))==np.floor(np.log2(q['counts'][c])))
    assert np.all(fine[a]==fine[b]) and np.all(fine[a]!=fine[c]) and np.all(broad[a]==broad[c])
    assert np.all([r[j][:3]!=r[i][:3] and r[j] not in r[i] and r[i] not in r[j]for i,j in zip(a,c)])
    q,inv,n=np.unique(a,return_inverse=True,return_counts=True)
    assert np.array_equal(q,g['query'])
    for j,m in enumerate(g['margin']):
        assert np.allclose(x[j],np.bincount(inv.ravel(),weights=np.where(abs(m)<1e-6,.5,m>0))/n)
    fam=g['parent'];cnt=Counter(fam)
    # Cluster by coarse family, paired resampling. Descriptive sensitivity only.
    bins=np.unique(fam);rng=np.random.default_rng(1636)
    num=np.array([(fam==b).sum()for b in bins])
    idx=rng.integers(0,len(num),(4000,len(num)))
    def pairs(i,j):
        v=x[i]-x[j]
        t=np.array([v[fam==b].sum()for b in bins])
        return dict(mean=v.mean(),ci=np.quantile(t[idx].sum(1)/num[idx].sum(1),[.025,.975]),
            improved=int((v>1e-8).sum()),worse=int((v< -1e-8).sum()))
    return dict(**t,top_groups=sorted(cnt.values(),reverse=True)[:4],mean=x.mean(1),
        family_equal=np.mean([x[:,fam==b].mean(1) for b in bins],axis=0),
        final_initial=pairs(9,1),final_second=pairs(9,3),final_source=pairs(9,0),prior_source=pairs(10,0))
def categories():
    z=ar(1619,'audit');v=ar(1619,'votes')['counts'];y=z['y'];valid=z['valid']
    assert np.all(v.sum(2)==9)
    assert np.array_equal(z['fold'],[int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],'big')%5 for s in ob(1096,'roots')])
    votes=v[valid];pred=votes.argmax(-1);y=y[valid]
    return dict(n=len(y),class_counts=np.bincount(y),hits=(pred==y[:,None]).sum(0),
        groups=ob(1619,'protocol')['groups'],confident=[[(votes[:,0,k]>=6).sum(),((votes[:,0,k]>=6)&(y==k)).sum()]for k in range(4)])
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
def previous():
    y=ob(1572,'labels');idx={tuple(z[:3]):i for i,z in enumerate(y)}
    s=ob(1572,'source');out=ob(1604,'previous_output')
    assert out['original']==[' '.join(row)for row in s]
    results={};pred=ar(1603,'previous_audit')['pred']
    for c,name in enumerate(['frequency','local','aligned']):
        w=ob(1604,'previous_'+name+'_terms')
        correct=[w[i][6] in t[-1]for i,t in enumerate(y)]
        pairs=[(i,idx[a,b,1])for i,(a,b,p,*_)in enumerate(y)if not p]
        results[name]=dict(hits=sum(correct),both=sum(correct[i]and correct[j]for i,j in pairs),
            drift=sum(pred[i,1,c]!=pred[j,1,c]for i,j in pairs))
    return results
def disjoint():
    older=set(sum(ob(1572,'source'),[]));info={}
    for k in (1600,1615,1622,1630):
        t=ob(k,'labels');src=ob(k,'source')
        if k!=1600:
            names={r[6] for r in t if r[0]=='people'};heads={r[8]for r in t if r[0]=='noun'}
            assert not (names|heads)&older and len(names)==16
            info[k]=[len(names),len(heads)]
        older.update(sum(src,[]))
    return info
def audit():
    jobs=[1594,1595,1596,1600,1601,1603,1604,1606,1607,1608,1609,1610]+list(range(1612,1636))
    failed=[1601,1603,1628]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','scoring.json','output.json'))for k in plan['files'])
        if i in (1604,1610,1614,1618,1621,1625,1627,1633,1635):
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

cpu,rows,hashes=audit()
lexical=read(E/'lexical.json')
assert sha('scripts/review_ed_v1611.py')==lexical['review']
for k,v in lexical['inputs'].items():assert sha(k)==v
result=dict(cpu=cpu,lexical=lexical['aggregates'],trace=contrast(),classes=categories(),disjoint=disjoint(),previous=previous(),
    analogy=ob(1635,'analogy'),panels={})
for a,b,c in [(1600,1607,1604),(1600,1609,1610),(1600,1613,1614),(1615,1617,1618),(1615,1620,1621),
    (1622,1624,1625),(1622,1626,1627),(1630,1632,1633),(1630,1634,1635)]:
    result['panels'][c]=panel(a,b,c)
guard()
write('scores',result)
write('verification',dict(jobs=rows,verified_inputs=hashes,scoring={str(k):v for k,v in extra.items()}))
write('verified',dict(script=sha(__file__),files={k:sha(E/(k+'.json')) for k in ('scores','verification','lexical','recovery','previous_recovery')},
          inputs=len(hashes),scored=len(extra),cpu=cpu))
print(cpu)
print('verified',len(hashes),len(extra))
