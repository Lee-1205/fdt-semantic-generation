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
    jobs=[1787,1788,1789,1790,1791,1792,1793,1794,1795,1796,1797,1798,1800,1801,1802,1803,1804,1805,1806,1807,1808]
    failed=[1803]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1789,1790,1791,1792,1793,1794,1795,1796,1797,1798,1800,1801,1802,1803,1805,1807,1808]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1796,1798,1808]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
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


def inputs():
    q=ar('946c','choice');b=ar(1355,'boundaries');o=b['o'];a=ar(1758,'scoring')
    lab={o[i]+k:h for i,(_,row,_,_)in enumerate(ob(900,'scoring')['test'])for k,h in row}
    assert set(lab)==set(q['test'])and len(lab)==28375
    sel=np.array([lab[t]>=26 for t in q['test']])
    p=q['test'][sel];G=q['gold'][sel]
    assert len(G)==15415 and (G>=0).sum()==15266
    d=b['doc'][np.searchsorted(o,p,side='right')-1]
    assert len(set(d))==66 and not set(d)&set(ar(1354,'boundaries')['doc'])
    pos=ar(1759,'result')['pos'];index=np.full(o[-1],-1);index[pos]=np.arange(len(pos));i=index[p];seen=i>=0
    data=ar(1759,'result')
    x=np.where(seen,data['group'][i],-1)
    assert np.array_equal(d[seen],data['doc'][i[seen]])
    w=ar(1100,'dev_audit')['surface'][p]
    m=ar(1100,'dev')['mark'][p];g=ar(1758,'bank')['o']
    assert np.array_equal(ar(1100,'dev_audit')['family'][p][seen],a['f'][g[x[seen]]])
    inv={ (int(k),int(t)):j for j,(k,t)in enumerate(zip(np.repeat(np.arange(len(g)-1),np.diff(g)),a['h'])) }
    assert len(inv)==len(a['h'])
    gold=np.array([inv.get((r,h),-1)for r,h in zip(x,G)])
    return p,d,w,m,x,g,gold,i,G

a=ar(1802,'results');q=ar(1778,'results')
assert np.array_equal(a['pos'],q['pos']) and np.array_equal(a['group'],q['group'])
assert np.array_equal(a['pred'][:,0],q['pred'][:,ob(1778,'protocol')['methods'].index('add_standard')])
m=ob(1802,'protocol')['methods'];v=a['pred']
p,d,s,tag,x,g,y,i,G=inputs()
# Target-blind check for any repeat of a neighbouring word under an identical predicate.
seen=i>=0
near=ar(1775,'dev')['idx']
bucket=defaultdict(set)
keys=ar(1758,'scoring')
owners={key:n for n,key in enumerate(keys['f'][g[:-1]])}
train=ar(1752,'scoring')['f'];guide=ar(1752,'answers')['goal']
for pos,(u,vv)in enumerate([(train[guide],ar(1775,'fit')['idx']),(ar(1757,'gloss')['f'],ar(1775,'gloss')['idx'])]):
    for j,(root,words)in enumerate(zip(u,vv)):
        if j%8192==0:guard()
        bucket[owners[root]].update(int(k) for k in words if k>=0)
hit=np.array([bool(r>=0 and bucket[r].intersection(near[t]))for r,t in zip(x,i)])
pred=v[i];ok=(pred==y[:,None])&(y>=0)[:,None]

lex=ob(1096,'roots');roots=keys['f'][g[np.maximum(x,0)]]
possible=y>=0;multi=(np.diff(g)[x]>1)&possible
not_be=seen&(roots!=lex.index('be'))
no_overlap=multi&~hit
def interval(delta,mask,cluster):
    u,j=np.unique(cluster[mask],return_inverse=True)
    j=j.ravel();c=np.bincount(j);s=np.bincount(j,weights=delta[mask])
    rng=np.random.default_rng(1803)
    runs=[]
    for _ in range(30):
        r=rng.integers(len(u),size=(100,len(u)))
        runs.extend(s[r].sum(1)/c[r].sum(1))
    return dict(groups=len(u),wins=(s>0).sum(),drops=(s<0).sum(),ci=np.quantile(runs,[.025,.975]))
delta=ok[:,2].astype(int)-ok[:,0]
natural={}
for field,mask in [('all',p>=0),('multi',multi),('be',seen&~not_be),('other',possible&not_be),
    ('no_overlap',no_overlap),('other_disjoint',no_overlap&not_be),('noun_right',seen&(a['noun'][i,0]>=0))]:
    natural[field]=dict(n=mask.sum(),correct=ok[mask].sum(0),gains=(delta[mask]>0).sum(),lost=(delta[mask]<0).sum(),
        by_doc=interval(delta,mask,d),by_root=interval(delta,mask,x))
print(m)
for k,z in natural.items():print(k,z['n'],z['correct'],z['gains'],z['lost'],z['by_doc']['ci'])
print(ar(1801,'weights')['both'][-4:])
assert len(p)==15415 and ok[:,0].sum()==7350

gated=ar(1805,'results')
assert np.array_equal(gated['pos'],a['pos']) and np.array_equal(gated['pred'][:,:2],a['pred'][:,[0,2]])
freq=ar(1210,'frequencies');testroot=keys['f'][g[gated['group']]]
total=freq['total'][testroot];raw=freq['trans'][testroot]
allow=(total>=10)&(2*(raw+1)>=total+2)&(a['noun'][:,0]>=0)
assert np.array_equal(allow,gated['allowed'])
assert np.array_equal(gated['pred'][:,2],np.where(allow,a['pred'][:,2],a['pred'][:,0]))
assert not allow[testroot==lex.index('be')].any()
ok2=(gated['pred'][i]==y[:,None])&(y>=0)[:,None]
focused=seen&allow[i]
report=dict()
for key,mask in [('all',p>=0),('other',possible&not_be),('touched',focused),('disjoint',no_overlap)]:
    diff=ok2[:,2].astype(int)-ok2[:,0]
    report[key]=dict(n=mask.sum(),hits=ok2[mask].sum(0),gain=(diff[mask]>0).sum(),drop=(diff[mask]<0).sum(),docs=interval(diff,mask,d))
print('gated',report['all'],report['touched'])
analysis=dict(natural=natural,methods=m,gate_names=ob(1805,'protocol')['methods'],gated=report,weights=ar(1801,'weights')['both'][-4:])
L=ob(1787,'labels');Y=ob(1733,'labels')
assert all(s['original']==' '.join(wd)for s,wd in zip(L,ob(1787,'source')['sentences']))
assert len({s['base'] for s in L})==12 and len({s['object']for s in L})==48
old=set(ar(1770,'links')['obj']);novel={lex.index(s['object']) for s in L}
block=set(ob(1787,'exclude'));bank=ar(1791,'observed')
assert not old&novel and old|novel==block and len(block)==116
assert not block.intersection(bank['obj']) and not block.intersection(bank['samples'][:,2])
assert len(set(s['original'] for s in L))==192
D=ar(1790,'prior');elig=D['good'];assert len(elig)==508
for t in elig:
    if t>=320:
        z=L[t-320]
        assert lex[D['obj'][t]]==z['object']and lex[D['src'][t]]==z['base']
    else:
        assert D['obj'][t] in old
for j in range(2):
    f=ar(1794,'geometry'+str(j))
    assert np.array_equal(f['words'],bank['pairs'][np.searchsorted(bank['pairs'][:,0],f['words']),0])
    assert np.array_equal(f['row'][f['pos']],f['owner'])
    assert np.array_equal(f['sense'],bank['pairs'][f['entry'],1])
    assert np.array_equal(bank['pairs'][f['entry'],0],D['src'][elig][f['row']])
    assert np.all(f['words']!=D['src'][elig][f['owner']])
    pairs=set(map(tuple,bank['pairs']))
    assert all((u,t)in pairs for u,t in zip(f['words'],f['sense'][f['pos']]))
dec=ob(1796,'generated');fixed=ob(1798,'generated')
def grade(c):
    y=np.array([q['original']for q in Y+L],object);b=np.arange(len(y))
    day=y.copy()
    for q in range(320,len(y)):day[q]=y[q].rsplit(' ',1)[0]+' '+L[(q-320)^8]['day']
    out={}
    for name,truth in [('source_predicate',y),('toggle',y[b^4]),('voice',y[b^2]),('day',day),('patient',y[b^1]),('remove',np.full(len(y),None,dtype=object))]:
        sent=np.array(c[name]['sent'],object)
        out[name]=[(sent[:320]==truth[:320]).sum(),(sent[320:]==truth[320:]).sum()]
    return out
restore=dict(original=grade(dec),updated=grade(fixed))
print('restore',restore)
def result(mask):
    assert len(mask)==192
    h=np.array(mask,dtype=int);verb=h.reshape(12,-1)
    return dict(correct=h.sum(),pairs=(h[::2]*h[1::2]).sum(),per_verb=verb.sum(1),per_voice=h.reshape(-1,2,2).sum((0,2)),
        per_polarity=h.reshape(-1,2,2,2).sum((0,2,3)))
scores={};surface={};base=ar(1794,'geometry0')
for c in [0,1]:
    pre='mode'+str(c)+'_'
    v=ar(1794,'decisions'+str(c))
    for name,seq in v.items():
        scores[pre+name]=result([w in q['meanings']for w,q in zip(seq[320:],L)])
    for name,seq in ar(1794,'words'+str(c)).items():
        gen=dec[pre+name];sent=gen['sent']
        assert all(u<0 or not s or lex[u]==b for u,s,b in zip(seq,sent,gen['base']))
        valid=[];matched=[]
        for k,(u,z) in enumerate(zip(seq[320:],L)):
            s=sent[320+k]
            legit=(u>=0 and lex[u]in z['accept'])
            matched.append(legit)
            valid.append(legit and bool(s))
        surface[pre+name]=dict(previous=sum(z==y['target']for z,y in zip(sent,Y)),
           new=result(valid),lemma=sum(matched),missing=sum(s is None for s in sent[320:]))
assert np.array_equal(ar(1794,'decisions0')['previous'],ar(1794,'decisions1')['previous'])
def study(z):
    a=z['mode0_full']['per_verb'];b=z['mode0_previous']['per_verb']
    ix=np.random.default_rng(1809).integers(12,size=(20000,12))
    return dict(win=(a>b).sum(),tie=(a==b).sum(),loss=(a<b).sum(),delta_ci=np.quantile(((a-b)[ix]).mean(1)/16,[.025,.975]))
evidence=dict(keys=[z['base']for z in L[::16]],sense=scores,english=surface,contrast=study(scores),language=study({k:r['new']for k,r in surface.items()}))
print('per verbs',evidence['keys'],scores['mode0_full'],scores['mode0_previous'],evidence['contrast'],evidence['language'])
print('new',surface['mode0_full'])
fresh=ob(1804,'labels');added=ob(1808,'generated')
def score_count():
    result={};bad=[]
    assert len(fresh)==120
    for key,seq in added.items():
        hit=[]
        for j,sentence in enumerate(seq):
            other=j
            if key=='voice':other=j^1
            if key=='toggle':other=j^2
            if key=='time':other=(j//24)*24+(j+12)%24
            if key=='amount' and fresh[j]['quantity']:other=j+(4 if fresh[j]['quantity']=='two' else -4)
            right=sentence==fresh[other]['original']
            hit.append(right)
            if not right and key=='packet_new':bad.append(dict(expected=fresh[j]['original'],actual=sentence))
        r=np.array(hit)
        result[key]=dict(success=r.sum(),abstain=sum(x is None for x in seq),roots=r.reshape(5,24).sum(1),
                         plural=r.reshape(-1,12)[:,4:].sum())
    return result,bad
transfer,misses=score_count()
print('transfer',transfer)
detail=[dict(original=q['original'],same=fixed['source_predicate']['sent'][j],alternative=dec['mode0_full']['sent'][j],
         prior=dec['mode0_global']['sent'][j],role=dec['mode0_role']['sent'][j]) for j,q in enumerate(Y+L)]
cpu,rows,files=audit()
cpu['adaptive_range']=[fun(ob(j,'cpu_preflight_owned/final_status')['memory']['adaptive_private_bytes']for j in rows)for fun in (min,max)]
report=dict(profiles=ob(1791,'inventory'),fit=ob(1792,'fit'),sets=ob(1794,'inventory'),natural=analysis,controls=evidence,
    restore=restore,transfer=transfer,transfer_verbs=[z['base']for z in fresh[::24]])
print(cpu)
for j in [1800,1801,1802,1803,1804,1805,1806,1807,1808]:
    assert any(k.endswith('memory_ed_v1799.py')for k in ob(j,'proposal')['files'])
# A resource pause may already have written its exit log to the evidence folder.
# Keep it intact. Never append to an existing result tree.
E.mkdir(exist_ok=True)
assert not (E/'finish').exists()
pre=E;E=E/'finish';E.mkdir()
write('details',dict(rows=detail,errors=misses))
write('interpretation',report)
write('trace',dict(rows=rows,inputs=files,extra={str(k):v for k,v in extra.items()}))
write('complete',dict(cpu=cpu,script=sha(__file__),files={str(f.relative_to(pre)):sha(f)for f in list(pre.glob('*.json'))+list(E.glob('*.json'))}))
