"""V1032. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_SERVE_TRANSFER_20261217_evidence')
import numpy as np
keys=list(map(str,range(1029,1032)))
fail={'1030'}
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
            if num in ('1019','1024'):assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']==plan['max_calls']
        if num in ('1022','1023','1024','1025','1026','1027'):
            assert not any(Path(p).name in {'fit.json','references.json','reports_ed_v1017.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row

from data_ed_v779 import tokenizer
from collections import Counter
encoder=tokenizer()
forms=['serve','served','serves','serving','Serve','Serving','service','server','\uc11c\ube0c']
tokens={}
for q in forms:
    for s in [q,' '+q]:
        ids=encoder.encode_ordinary(s)
        assert encoder.decode(ids)==s
        tokens[s]=[ids,[encoder.decode([i])for i in ids]]
for example in ['They serve first in tennis.','They serve time in prison.','They serve food.','They serve in the army.']:
    tokens[example]=encoder.encode_ordinary(example)
    assert tokens[example][1]==10505
E.mkdir()
out={}
for label,digest,ns in [('events','c685c572af05fe57b4abf9cff9858a0a3594b963f4e53af3905287ef8e705892','EVENTS'),('balanced','7bb0b67f3f0a3c540396cb4bdaa0a7d8ebf4902a3e9689d3a43d33d58f9bd8a6','POLARITY')]:
    folder=E.parent/('FDT_REPORT_'+ns+'_20261217_evidence')
    assert sha(folder/'summary.json')==digest
    audit.update(read(folder/'audit.json'))
    out[label]=read(folder/'summary.json')
out['tokenizer']=tokens
v=read(art(1017)/'vocab.json')
m=np.load(art(1029)/'signed.npz')
T=np.load(art(1017)/'table.npz')['value'][:,:96]
out['fit']=dict(columns=[v[j]for j in (m['value']@T.T).argmax(1)],history=m['history'].tolist(),cut=float(m['mid']))
tr,labels=read(art(1029)/'train.json')
assert len(tr)==1440 and not {w for r in tr for w in r}&{'serve','served','serves','serving'}
r=read(art(1017)/'references.json')['clues'][:256]
raw=np.load(art(1031)/'raw.npz')
prev=np.load(art(1027)/'raw.npz')
parts=['failed to serve','did not fail to serve','did fail to serve','had failed to serve','never failed to serve','never managed to serve','did not actually fail to serve','had not failed to serve','was unable to serve','almost served']
rows={};scores={}
for key,neg in zip(parts,[1,0,1,1,0,1,0,0,1,1],strict=True):
    guard()
    x=raw[key];ext=raw[key+'_extension']
    if key in prev:assert np.array_equal(x[:,20:27],prev[key][:256,40:47])
    items=[]
    for row,t in zip(x,r):
        tok=row[:20].tolist()
        actual=' '.join(v[j] for j in tok[:tok.index(len(v)-1)if len(v)-1 in tok else len(tok)])
        front,topic=t['y'].split(' . the topic')
        if neg and not t['facts'][-1]:front=front.removesuffix(' served')+' did not serve'
        if not neg and t['facts'][-1]:front=front.removesuffix(' did not serve')+' served'
        gold=front+' . the topic'+topic
        items.append(dict(actual=actual,exact=bool(actual==gold and len(v)-1 in tok),gold=gold,eos=len(v)-1 in tok))
    rows[key]=items
    exact=np.array([t['exact'] for t in items])
    joint=(x[:,-1]==neg)&(x[:,-3]==[t['facts'][-2]for t in r])&(x[:,20:25]==[t['marks']for t in r]).all(1)
    scores[key]=dict(n=256,neg=neg,original=int(sum(x[:,-2]==neg)),signed=int(sum(x[:,-1]==neg)),topic=int(sum(x[:,-3]==[t['facts'][-2]for t in r])),exact=int(exact.sum()),frame=int(sum(joint)),eos=sum(t['eos']for t in items),miss_after_joint=int(sum(joint&~exact)),extended=int(sum(ext)),extended_exact=int(sum(ext&exact)))
out['transfer']=scores
for n in ('1020','1024'):
    z=read(Path('runs/ed_v'+n+'_dec17/result.json'))
    del z['memory']
    out[n]=z
assert out['1020']['seeds']==out['1024']['seeds']
for k,q in [('audit',audit),('results',out),('decoded',rows)]:
    path=E/(k+'.json')
    with path.open('x')as f:json.dump(q,f,sort_keys=True,indent=1)
    print(k,sha(path))
print(scores)
