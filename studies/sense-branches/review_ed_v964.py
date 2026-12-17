"""V964. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_SENSE_BRANCHES_20261217_evidence')
import numpy as np
keys='942 943 944 945 946 946b 946c 947 947b 948 949 949b 949c 950 951 952 953 953b 954 955 956 957 958 959 960 961 962 963'.split()
fail=set('946 946b 947 949 949b 953'.split())
audit={}
for num in keys:
    q=art(num);guard()
    row=dict(files={p.name:sha(p)for p in q.iterdir()if p.is_file()})
    if num not in ['951','954','958']:
        t=q/'cpu_preflight_owned/final_status.json';a=read(t)
        assert a['actual']['identity_verified']and a['exit']['all_owned_processes_gone']and a['launches']==1
        assert a['status']==('STOPPED'if num in fail else 'CPU_PREFLIGHT_PASS')
        plan=read(q/'proposal.json')
        assert plan['authorized']==False
        for path,d in plan['files'].items():
            guard();assert sha(path)==d
        if num not in fail:
            assert a['worker_exit_code']==0 and a['report']['plan_SHA']==row['files']['proposal.json']
            assert a['report']['updates']==0 and a['report']['calls']==plan['max_calls']
        if num in ('943','945','947b','949c','952','956','959','962'):
            assert not (set(Path(v).name for v in plan['files'])&{'labels.json','translation.json','scoring.json','semcor.zip','contrasts.npz','choice.npz'})
        if num in ('952','956','959'):
            assert 'scoring' not in Path('scripts/check_ed_v'+num+'.py').read_text()
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row
results={k:read(art(k)/'metrics.json') for k in ('946c','948','950','953b','957','960','963')}
for k in ('942','943','944','945','947b','949c','955','961'):
    a=read(art(k)/'audit.json')
    if k=='944':
        for n in ('docs','spellings','lemma'):a[n]=len(a[n])
    if k=='955':a['accepted']=len(a['accepted'])
    results[k]=a
results['949c']['diagnostic']=read(art('949c')/'diagnostic.json')
# Independent checks without running any network.
T=np.load(art('915b')/'contrasts.npz')
u=np.load(art(900)/'split.npz')
words=u['ids'][u['offsets'][30894]+T['index'][T['triples'][:,0]]]
assert len(np.unique(words))==583 and len(words)==8535
for k,name,q in [('946c','with_prior',results['946c']['contrast']['all']['metrics']['with_prior'][0]),
    ('948','auto',results['948']['all']['macro']['auto']),('950','kc_sub',results['950']['stats']['all']['macro']['kc_sub'])]:
    v=np.load(art(k)/'margins.npz')[name]
    points=np.where(np.abs(v)<=1.e-6,.5,(v>0).astype(float))
    assert abs(np.mean([points[words==w].mean()for w in np.unique(words)])-q)<1.e-10
# For two senses with two shared spellings, complete subtraction must cancel.
for mode in ('switch','repeat'):
    for k in ('p0','p50','p100'):
        m=np.array(read(art(960)/(mode+'_'+k+'.json')))
        got=m[:,:,1]==m[:,:,0]
        r=results['960'][mode][k]
        assert int(got.all(1).sum())==r['both']
        assert int(got.reshape(96,4).all(1).sum())==r['both_orders']
    assert results['960'][mode]['p0']['both']==results['963'][mode]['raw']['both']
    assert results['960'][mode]['p100']['repeated_winner']==0
assert results['960']['switch']['p0']['both']==results['957']['analysis']['scoped']['records']['no_prior']['strict_two']
examples=[]
for n,(a,b)in enumerate([('954','switch'),('958','repeat')]):
    rows=read(art(a)/'sentences.json')
    truth=read(art(954)/'labels.json')
    panels={k:read(art(960)/(b+'_'+k+'.json'))for k in ('p0','p50','p100')}
    for j,v in enumerate(rows):
        examples.append(dict(panel=b,word=truth[j//16]['target'],text=v,measures={k:panel[j] for k,panel in panels.items()}))
calls=sum(v.get('calls')or 0 for v in audit.values())
assert calls==12 and len(examples)==384
guard()
E.mkdir(exist_ok=False)
for name,data in [('audit',audit),('results',results),('interventions',examples)]:
    f=E/(name+'.json')
    with f.open('x')as h:json.dump(data,h,indent=1)
    print(name,sha(f))
print('verified',len(keys),'stopped',len(fail),'calls',calls,'seconds',time.monotonic()-start)
