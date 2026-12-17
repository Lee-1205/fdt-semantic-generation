"""V1016. Post-run independent score and audit. No inference. Run only once in the local research root."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>110*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_CONTEXT_TRANSFER_20261217_evidence')
import numpy as np
keys=list(map(str,range(993,1016)))
fail={'1014'}
audit={}
for num in keys:
    q=art(num);guard()
    row=dict(files={p.name:sha(p)for p in q.iterdir()if p.is_file()})
    if num not in ['993','1001','1002']:
        t=q/'cpu_preflight_owned/final_status.json';a=read(t)
        assert a['actual']['identity_verified']and a['exit']['all_owned_processes_gone']and a['launches']==1
        assert a['status']==('STOPPED'if num in fail else 'CPU_PREFLIGHT_PASS')
        plan=read(q/'proposal.json')
        assert plan['authorized']==False
        for path,d in plan['files'].items():
            guard();assert sha(path)==d
        if num not in fail:
            assert a['worker_exit_code']==0 and a['report']['plan_SHA']==row['files']['proposal.json']
            if num in ('996','1010'):assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']==plan['max_calls']
        if num in ('994','999','1003','1006','1008','1012','1013'):
            assert not (set(Path(v).name for v in plan['files'])&{'labels.json','translation.json','scoring.json','semcor.zip','contrasts.npz','choice.npz'})
        if num in ('999','1006','1013'):
            assert not any('test_labels' in p or 'lesson_labels' in p or 'evaluation.npz'in p for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row

for n in ['996','1010']:
    d=Path('runs/ed_v'+n+'_dec17')
    nat=read(d/'root_terminal_native.json')
    t=read(d/'final_status.json');q=read(d/'result.json')
    assert nat['sha']==q['plan_SHA']==sha(d/'plan.json') and len(nat['seen'])==4
    assert nat['ownerExit']==t['exit_code']==0 and not nat['remaining'] and t['exit']['all_owned_processes_gone']
    assert t['status']=='COMPLETE'and t['launches']==1 and t['actual']['identity_verified']
    assert read(d/'progress.json')['phase']=='terminal' and read(d/'latest.json')['updates']==q['updates']
    for k,h in q['exports'].items():guard();assert sha(d/k)==h
    audit[n]['gpu']=dict(plan=q['plan_SHA'],terminal=sha(d/'final_status.json'),result=sha(d/'result.json'),native=sha(d/'root_terminal_native.json'),all_gone=True)
def load(n,f='audit'):return read(art(n)/(f+'.json'))
results={str(n):load(n,f)for n,f in [(995,'audit'),(997,'audit'),(998,'audit'),(1000,'metrics'),(1004,'audit'),(1005,'audit'),(1007,'metrics'),(1008,'audit'),(1009,'audit'),(1011,'summary'),(1015,'summary')]}
results['996']=results['997'].pop('result')
results['1010']=read(Path('runs/ed_v1010_dec17/result.json'))
for n in ('996','1010'):
    results[n].pop('memory')
# Reconstruct independent per-site counts without V1007 summary selectors.
guide=load(998)['serve']
keys=['01079961','02714981','01182648','02416751']
v=load(900,'keys')['vocab'];ids=[v.index(x)for x in ('serve','serves','served','serving')]
vocab=load(1009,'english')
target=np.load(art(1009)/'evaluation.npz')['y']
for label,n,num,ln in [('test',994,993,'test_labels'),('fresh',1003,1002,'labels')]:
    q=dict(np.load(art(n)/'scoped.npz'))
    scores=dict(np.load(art(1006)/(label+'.npz')))
    truth=load(num,ln)
    pos=np.flatnonzero(np.isin(q['x'],ids))
    assert len(pos)==len(truth)
    pred=dict(np.load(art(1013)/(label+'.npz')))
    selected=[t for t in truth if t in keys]
    for mode in scores:
        total=[0,0]
        for t,i in zip(truth,pos):
            p=slice(*q['ptr'][i:i+2]);ref=guide[t][0]
            guesses=q['key'][p][scores[mode][p]==scores[mode][p].max()]
            total[int(t not in keys)]+=int(guesses.tolist()==[ref])
        tab=results['1007'][label][mode]
        assert total==[sum(tab[:4]),sum(tab[4:])]
    for mode in pred:
        z=[sum(target[guide[t][0]]==pred[mode][i] for i,t in zip(pos,truth) if (t in keys)==flag)for flag in [True,False]]
        assert z==results['1015']['arms'][mode][label]
guard()
# Verify true sparse equalities, before hashing or projection
g=dict(np.load(art(942)/'definition.npz'))
def vec(i):
    p=slice(*g['offset'][i:i+2])
    return g['group'][p].tobytes()+g['mass'][p].tobytes()
assert vec(58228)==vec(58233)
r=read(art(1008)/'audit.json')
usage=np.load(art(1008)/'basis.npz')['usage']
h=[vec(i) for i in range(len(usage))]
for k,result in [('group',h),('augmented',[(v,u.tobytes())for v,u in zip(h,usage)])]:
    idx=[j for j,z in enumerate(h) if z]
    assert len({result[i]for i in idx})==r[k]['nonempty']['distinct']
    bad=0
    for l,b in zip(g['ext'],g['ext'][1:]):
        if b-l>1:
            t=[result[i]for i in g['more'][l:b]if h[i]]
            bad+=int(len(t)!=len(set(t)))
    assert bad==r[k]['at_least_one_collision']
assert not np.array_equal(usage[58228],usage[58233])
# Recompute natural-site transfer counts from raw, including missing candidate sites.
f=np.load(art(1012)/'control.npz')
obs=np.load('research/artifacts/ed_v946c_dec17/choice.npz')
outs=np.load(art(1013)/'natural.npz')
for m,pred in outs.items():
    full=np.full(153559,-1,'i');full[f['ix']]=pred
    ctrl=np.full_like(full,-1);ctrl[f['ix']]=pred[f['dest']]
    for k,name in [('train','seen'),('test','held')]:
        ix=np.isin(obs['gold'],np.load(art(1009)/'evaluation.npz')[k])
        y=target[obs['gold'][ix]]
        rep=results['1015']['arms'][m][name]
        assert rep['applied']==[int((full[obs['test'][ix]]==y).sum()),len(y)]
        assert rep['permuted']==int((ctrl[obs['test'][ix]]==y).sum())
assert results['1015']['missing']==292
E.mkdir(exist_ok=False)
for name,doc in [('audit',audit),('combined',results)]:
    with (E/(name+'.json')).open('x')as f:json.dump(doc,f,indent=1)
    print(name,sha(E/(name+'.json')))
print('Verified',len(audit),'stages',sum('all_gone'in q for q in audit.values()),'CPU, 2 GPU')
