"""V1183. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_ARGUMENT_FIDELITY_20261217_evidence')
import numpy as np

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    with (E/(name+'.json')).open('x',encoding='utf8')as f:json.dump(val,f,allow_nan=False,indent=1)
checks={};seen={}
for i in range(1182,1183):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']==p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))

cross=read(E/'cross_audit.json')
for k,v in cross['pins'].items():assert sha(E/k)==v
a=read(E/'local_cross_examples.json')
src=ob(1178,'source');test=ob(1182,'inputs');score=read(E/'cross.json')
assert test==[['Kate','must','count',c,'peaches','.']for c in ['three','four']]
stats={}
for arm in ['before','after']:
    q=ar(1182,arm+'_packet');audit=ar(1182,arm+'_audit')
    assert audit['o'].tolist()==[0,6,12]
    h=audit['h'].tolist();sites=audit['site'].tolist()
    idx={r[0]:j for j,r in enumerate(h)}
    for key in ('bind','front','exchange'):
        z=ob(1182,arm+'_'+key)
        hits=0
        for i,id0 in enumerate((331,337)):
            prev=src[id0]
            assert prev[4]=='peachs' and prev[:4]+prev[5:]==test[i][:4]+test[i][5:]
            j=idx.get(i);gold=[w.lower()for w in test[i][:-1]]
            if j is None:continue
            l,r=q['offset'][j:j+2]
            got=[sites[l+x]-6*i for x in z['order'][j]]
            val=[z['values'][l+x]for x in z['order'][j]]
            if key=='exchange':gold[0],gold[4]=gold[4],gold[0]
            hits+=int(got==list(range(5))and h[j]==[i,i*6,i*6+2,i*6+4]and val==gold and z['out'][j]==' '.join(gold))
        stats[arm+'_'+key]=hits
        print(arm,key,z['out'],hits)
s=score['front']['scores']['total']
assert len(a['front'])==1176
ok=sum(v['correct']and z['swapped']for v,z in zip(a['front'],a['exchange']))
assert ok==1138
assert all(r['correct']==False for r in a['front'] if r['id'] in (331,337))
assert len([r for r in a['front']if r['id']in(331,337)])==2
counts=dict(n=2,readouts=stats,raw_unchanged=s['correct'],clean_subset=dict(hits=1138,n=1174),paired_swap=ok)
guard()
write('correction',counts)
write('end',dict(worker=checks,review=sha(__file__),pins={k.name:sha(k)for k in E.glob('*.json')}))
