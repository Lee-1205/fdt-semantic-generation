"""V991. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_SENSE_EXPOSURE_20261217_evidence')
import numpy as np
keys=list(map(str,range(989,991)))
fail=set()
audit={}
for num in keys:
    q=art(num);guard()
    row=dict(files={p.name:sha(p)for p in q.iterdir()if p.is_file()})
    if num not in ['972','975','976','977']:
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
        if num in ('989',):
            assert not (set(Path(v).name for v in plan['files'])&{'labels.json','translation.json','scoring.json','semcor.zip','contrasts.npz','choice.npz'})
        if num in ('973',):
            assert 'scoring' not in Path('scripts/check_ed_v'+num+'.py').read_text()
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row
assert sha(E/'results.json')=='a87f8fbc2e904c650c2b4a22af6faabb1d8d1df8d2516b6dcd4ab503afd1da1a'
assert sha(E/'audit.json')=='ce562668ca3222f0d39803459f60243323065fe902373311749abc6620dbd8af'
seen=read(E/'audit.json')
for n,info in seen.items():
    for k,v in info['files'].items():
        guard()
        assert sha(art(n)/k)==v
results=read(E/'results.json')
for n in ('990','990T'):
    results[n]=read(art(990)/('metrics.json' if n=='990'else 'transfer.json'))
results['support']=read(art(990)/'support.json')
g=np.load(art(982)/'all.npz')['count']
u=np.load(art(945)/'predictions.npz')
v=np.load(art(989)/'corpus.npz')
score=np.load(art(983)/'corpus.npz')
assert np.array_equal(v['local'],score['local']) and np.array_equal(v['all'],score['all'])
h=u['address']
mask=g[h]==0
assert np.array_equal(v['local'][mask],v['reserve'][mask])
p=u['ptr'];row=np.repeat(np.arange(len(p)-1),np.diff(p))
mass=lambda z:np.bincount(row,weights=z*(~mask),minlength=len(p)-1)
err=float(abs(mass(v['local'])-mass(v['reserve'])).max())
assert err<2e-7
q=np.load(art('946c')/'choice.npz')
a=np.load(art(944)/'usage.npz')['size']
truth=q['gold'];subset=(truth>=0)&(a[truth]>0)&(g[truth]==0)
assert subset.sum()==648
for k in ('local','reserve','all','blend'):
    hits=[]
    for j,t in zip(q['test'][subset],truth[subset]):
        l,r=p[j:j+2]
        hits.append((l,r,t))
    prob=v[k]
    def hit(l,r,t):
        if l==r:return 0.
        top=h[l:r][prob[l:r]==prob[l:r].max()]
        return float((top==t).mean())
    assert abs(np.mean([hit(*x) for x in hits])-results['support']['old'][k][0])<1e-10
results['check']=dict(unsupported_candidates=int(mask.sum()),support_max_abs=err,all_owners=len([b for b in list(seen.values())+list(audit.values())if b.get('all_gone')]),neural_forwards=2,updates=0)
for name,data in [('support_audit',audit),('combined',results)]:
    f=E/(name+'.json')
    with f.open('x')as fp:json.dump(data,fp,indent=1)
    print(name,sha(f))
print(results['check'])
