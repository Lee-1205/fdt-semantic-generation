"""V1086. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_STATUS_SCOPE_20261217_evidence')
import numpy as np
keys=list(map(str,range(1084,1086)))
fail=set()
audit=read(E/'final_audit.json')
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
            if num=='1060':assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']<=plan['max_calls']
        if num in ('1059','1060'):
            assert not any(Path(p).name in {'training.json','labels.json','status_data_ed_v1058.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row

assert sha(E/'final.json')=='08f6a051201f6f9ba1f1a3736c1b7efe69c1f529e5529b377b2407419721370f'
assert sha(E/'final_audit.json')=='4a797b14621bd32ccee8727a663758a81111e817ff649d7ff14d98984430cf31'
import numpy as np
A=Path('research/artifacts')
m=read(A/'ed_v998_dec17/audit.json')['serve']
v=read(A/'ed_v1085_dec17/outputs.json')
g=np.array([58228,22147]*6+[m[k][0]for k in read(A/'ed_v993_dec17/test_labels.json')]+[k for k in [22147,58228,21698,58233,28836]for _ in range(8)])

import re
from collections import Counter
A=Path('research/artifacts')
V=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab']
ix={w:i for i,w in enumerate(V)}
r=np.load(A/'ed_v979_dec17/rows.npz')
exc=set(np.load(A/'ed_v995_dec17/encoding.npz')['excluded'].tolist())
xx,oo=r['x'],r['o']
sites=np.flatnonzero(np.isin(xx,[ix[w]for w in ['serve','serves','served','serving']]))
rows=[]
for at in sites:
    j=int(np.searchsorted(oo,at,side='right')-1)
    if j in exc:continue
    w=tuple(V[i]for i in xx[oo[j]:oo[j+1]])
    rows.append((j,at-oo[j],w))

def clean(line):return tuple(re.findall('[a-z]+|[0-9]+',line.lower()))
existing={row for _,_,row in rows}|set(map(clean,read(art(993)/'lesson_inputs.json')))
assert not set(map(clean,v['lines']))&existing
assert len(v['lines'])==len(g)==84 and len(rows)==1268
old=read(E/'final.json')
ref=np.load(art(1073)/'vote.npz')
scores={}
for rec in v['answers']:
    pairs=list(zip(v['candidates'],rec['votes']))
    assert all(len(h)==len(p) and k in h and abs(sum(p)-1)<2e-6 for (h,p),k in zip(pairs,g))
    hard=np.array([h[np.argmax(p)]for h,p in pairs])
    ok=hard==g
    if rec['label']=='frozen':
        assert np.allclose(rec['votes'][:12],ref['actual'],atol=1e-6)
        first=ok
    scores[rec['label']]=dict(diagnosis=int(ok[:12].sum()),previous=int(ok[12:44].sum()),fresh=int(ok[44:].sum()),groups=ok[44:].reshape(5,8).sum(1).tolist(),
        changes=[int((ok&~first).sum()),int((first&~ok).sum())],prison_weight=pairs[1][1][pairs[1][0].index(22147)],second_winner=int(hard[1]))
k=ix['sentence'];co=np.load(art(1084)/'co.npz')
old.update(collocation=dict(views=scores,teacher=co['lesson'][k].tolist(),weak=co['weak'][k].tolist(),classes=co['h'].tolist(),positions=len(rows),documents=len({j for j,i,w in rows}),sentence_rows=sum('sentence'in w for _,_,w in rows),near_count=int(co['count'][k]),train_exact=0))
print(scores)
guard()
if '--write'in sys.argv:
    for name,data in [('verified_audit.json',audit),('results.json',old)]:
        with (E/name).open('x')as f:json.dump(data,f,indent=1,sort_keys=True)
        print(name,sha(E/name))
