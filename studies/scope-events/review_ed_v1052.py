"""V1052. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
keys=list(map(str,range(1038,1052)))
fail=set()
audit=read(E/'audit.json')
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
            if num=='1036':assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']<=plan['max_calls']
        if num in ('1039','1040','1041','1042','1044','1045','1047','1048','1050','1051'):
            assert not any(Path(p).name in {'training.json','test.json','labels.json','events_ed_v1033.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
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
def score(data,encoder,decoder):
    d=art(data);q=art(encoder);p=art(decoder)
    guard()
    refs=read(d/'labels.json');texts=read(d/'input.json')
    for f in read(p/'proposal.json')['files']:
        assert Path(f).name not in ('input.json','location.npz','centers.npz','labels.json')
    seq=np.load(q/'packet.npz')
    v=seq['vec'];o=seq['doc']
    tok=np.load(p/'tokens.npy')
    assert tok.shape==(len(v),12) and len(v)==o[-1] and v.shape[1]==648
    k=np.load(q/'location.npz');cut=k['cuts'].astype(int);loc=k['positions']
    assert len(cut)==len(v)-len(refs)
    assert np.isfinite(v).all()and np.allclose(v[:,640:646].sum(1),1.)and np.allclose(v[:,646:].sum(1),1.)
    met=defaultdict(Counter);raw=[];off=Counter()
    for i,(s,r)in enumerate(zip(texts,refs)):
        guard()
        words=re.findall(r"[A-Za-z]+|[^\sA-Za-z]",s)
        fs=r['frames'];a,b=o[i:i+2]
        pred=cut[a-i:b-i-1].tolist()
        assert len(words)==r['words'] and all(0<=j<len(words)for j in pred)
        # Independent reconstruction of canonical reference from each annotated frame.
        expected=[]
        for day,giver,recv,num,item,act,neg in fs:
            verb=('did not '+('give','sell','send','lend','show','hand')[act] if neg else ('gave','sold','sent','lent','showed','handed')[act])
            expected.append('On '+day+', '+giver+' '+verb+' '+recv+' '+num+' '+item+'.')
        assert expected==r['y']
        out=[decode(x)for x in tok[a:b]]
        seq=[x if ok and utf else '' for x,ok,utf in out]
        targets=list(zip(*fs))
        lcs=sum(m.size for m in SequenceMatcher(None,expected,seq,autojunk=False).get_matching_blocks())
        ix=r['group']
        group=met[ix]
        group.update(docs=1,correct=int(seq==expected),foldcase=int([w.lower()for w in expected]==[w.lower()for w in seq]),events=len(fs),generated=len(seq),matched_block=lcs,eos=sum(int(ok)for _,ok,_ in out),utf8=sum(int(ok)for _,_,ok in out),fp=len(set(pred)-set(r['cut'])),fn=len(set(r['cut'])-set(pred)))
        if len(fs)==len(seq):
            group.update(aligned=len(fs))
            for j,(h,y,frame) in enumerate(zip(seq,expected,fs)):
                group.update(exact=int(h==y))
                start=0 if not j else pred[j-1]+1
                sx=[words[start+int(w)].lower()for w in loc[a+j,:5]]
                good=[int(x==w.lower()) for x,w in zip(sx,frame[:5])]
                action=int(np.argmax(v[a+j,640:646]))
                pol=int(np.argmax(v[a+j,646:]))
                good+=[int(action==frame[-2]),int(pol==frame[-1])]
                group.update(dict(zip(['day','actor','recipient','number','object','action','polarity'],good)))
                group.update(frame=int(all(good)),wrong_positive=int(frame[-1]==1 and pol==0),wrong_negative=int(frame[-1]==0 and pol==1),negative=frame[-1])
            for x,y in zip(r['cut'],pred):
                if x!=y:off[words[x]+' -> '+words[y]]=off.get(words[x]+' -> '+words[y],0)+1
        raw.append(dict(group=ix,cut=pred,output=out))
    save('raw_'+str(decoder)+'.json',raw)
    return dict(scores=met,shifts=off,lengths=read(d/'lengths.json'))
out={str(c):score(a,b,c)for a,b,c in [(1038,1039,1040),(1038,1041,1042),(1038,1044,1045),(1046,1047,1048),(1049,1050,1051)]}
final=out['1051']['scores']
tot=Counter()
for k,s in final.items():
    if not k.startswith('former_'):tot.update(s)
assert tot['events']==3128 and tot['docs']==420
print('new',dict(tot))
print('former',[(k,v['exact'],v['events'])for k,v in final.items()if k.startswith('former_')])
print('1051 shifts',out['1051']['shifts'])
print('1048 controls',dict(out['1048']['scores']['controls']))
for k,ref in [('1038','1046'),('1046','1049')]:
    print('repeat',k,ref,len(set(read(art(k)/'input.json'))&set(read(art(ref)/'input.json'))))
direct=read(E/'outputs.json')
orig=read(art(1033)/'test.json')
cases={}
for arm,w in direct.items():
    cases[arm]={name:sum(int(all(p['eos']) and all(p['valid'])and [x.lower()for x in p['y']]==[x.lower()for x in r['y']])for p,r in zip(w[name],orig[name]))for name in orig}
t=read('runs/ed_v1036_dec17/result.json')
assert all(sha(Path('runs/ed_v1036_dec17')/f)==h for f,h in t['exports'].items())
res=dict(pairs=read(E/'pairs.json'),foldcase=cases,stream=out,new=tot,train={k:t[k]for k in ('plan_SHA','seeds','updates','rows','calls','seconds','exports')})
save("results.json",res)
save("full_audit.json",audit)
print(len(audit),sha(E/'results.json'),sha(E/'full_audit.json'))
