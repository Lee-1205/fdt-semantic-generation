"""V1057. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_SCOPE_EVENTS_20261217_evidence')
import numpy as np
keys=list(map(str,range(1053,1056)))
fail=set()
audit=read(E/'full_audit.json')
for num in keys:
    q=art(num);guard()
    row=dict(files={p.name:sha(p)for p in q.iterdir()if p.is_file()})
    if num not in ['993','1001','1002']:
        t=q/'cpu_preflight_owned/final_status.json';a=read(t)
        if num=='1053':
            # This short-lived data writer had no live native observation; preserve that fact.
            assert 'actual' not in a and a['report']['calls']==0 and a['report']['updates']==0
            assert Path(a['command'][4]).name=='check_ed_v1053.py' and Path(a['command'][6])==q.resolve()/'proposal.json'
            from events_ed_v1033 import Random,facts,canonical
            rng=Random(595604)
            source=read(q/'input.json');ref=read(q/'labels.json')
            for ix in range(24):
                f=facts(rng,True,1)[0];f[5]=2
                for text,rec in zip(source[ix*15:ix*15+15],ref[ix*15:ix*15+15]):
                    assert text.startswith('On '+f[0]+', '+f[1]+' ')and text.endswith(' '+' '.join(f[2:5])+'.')
                    assert rec['yes']==canonical(f[:6]+[0]) and rec['no']==canonical(f[:6]+[1])
        else:assert a['actual']['identity_verified']
        assert a['exit']['all_owned_processes_gone']and a['launches']==1
        assert a['status']==('STOPPED'if num in fail else 'CPU_PREFLIGHT_PASS')
        plan=read(q/'proposal.json')
        assert plan['authorized']==False
        for path,d in plan['files'].items():
            guard();assert sha(path)==d
        if num not in fail:
            assert a['worker_exit_code']==0 and a['report']['plan_SHA']==row['files']['proposal.json']
            if num=='1036':assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']<=plan['max_calls']
        if num in ('1039','1040','1041','1042','1044','1045','1047','1048','1050','1051','1054','1055'):
            assert not any(Path(p).name in {'training.json','test.json','labels.json','events_ed_v1033.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId'])if 'actual'in a else None,exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row


from data_ed_v779 import tokenizer
from difflib import SequenceMatcher
from collections import Counter,defaultdict
import re
codec=tokenizer()
def decode(row):
    v=row.tolist()
    ok=199998 in v
    b=codec.decode_bytes(v[:v.index(199998)]if ok else v)
    return b.decode('utf-8','replace'),ok,b.decode('utf-8','replace').encode()==b
def save(k,v):
    with (E/k).open('x',encoding='utf8')as f:json.dump(v,f,sort_keys=True,indent=1)

labels=read(art(1053)/'labels.json')
lines=read(art(1053)/'input.json')
q=np.load(art(1054)/'packet.npz')
o=q['doc'];v=q['vec'];t=np.load(art(1055)/'tokens.npy')
assert len(v)==len(t) and len(labels)==len(o)-1==360
stats=defaultdict(Counter)
raw=[]
for i,r in enumerate(labels):
    a,b=o[i:i+2]
    text=[decode(x)for x in t[a:b]]
    decision=next((h for h in ('yes','no')if text==[(r[h],True,True)]),'other')
    d=stats[r['mode']]
    d.update([decision])
    d.update(rows=1,single=int(b-a==1))
    base=i//15*15
    if b==a+1 and o[base+1]==o[base]+1:
        j=o[base]
        delta=float(np.abs(v[a]-v[j]).max())
        d.update(same_hard=int(np.array_equal(v[a,640:646].argmax(),v[j,640:646].argmax()) and v[a,646:].argmax()==v[j,646:].argmax()),identical=int(delta==0),near=int(delta<1e-3))
    raw.append(dict(x=lines[i],status=r['status'],text=text,decision=decision))
print([(k,a.get('yes',0),a.get('no',0),a.get('other',0),a.get('near',0))for k,a in stats.items()])
print([s for s in raw[:9] if s['status']=='open'][:3])
counter=Counter(x['decision']for x in raw if x['status']=='open')
print(counter)
f=read(E/'results.json')
refs=read(art(1049)/'labels.json')[:420]
texts=read(art(1049)/'input.json')[:420]
rows=read(E/'raw_1051.json')[:420]
train=read(art(1033)/'training.json')
dev=sum(read(art(1033)/'test.json').values(),[])
ys=sum([r['y'] for r in refs],[])
assert len(set(ys))==3127 and not set(texts)&set(r['x']for r in train+dev)
for data in (train,dev,read(art(1038)/'labels.json'),read(art(1046)/'labels.json')):
    assert not set(ys)&{y for r in data for y in r['y']}
shifts=Counter()
for p,s,r in zip(rows,texts,refs):
    toks=re.findall(r'[A-Za-z]+|[^\sA-Za-z]',s)
    assert len(p['cut'])==len(r['cut'])
    for i,j in zip(p['cut'],r['cut']):
        if i!=j:shifts[str(i-j)+' '+toks[j]+' -> '+toks[i]]+=1
print(shifts)
f.update(status_challenge=stats,open=counter,new_shifts=shifts,new_unique_answers=len(set(ys)))
save('status_raw.json',raw);save('final.json',f);save('final_audit.json',audit)
print(len(audit),sha(E/'final.json'),sha(E/'final_audit.json'))
