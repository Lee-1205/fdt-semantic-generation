"""V1083. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
keys=list(map(str,range(1063,1083)))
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
            if num=='1060':assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']<=plan['max_calls']
        if num in ('1059','1060'):
            assert not any(Path(p).name in {'training.json','labels.json','status_data_ed_v1058.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row

from data_ed_v779 import tokenizer
from collections import Counter,defaultdict
codec=tokenizer()
def decode(u):
    v=u.tolist()
    eos=199998
    b=codec.decode_bytes(v[:v.index(eos) if eos in v else len(v)])
    try:return b.decode('utf-8'),eos in v,True
    except UnicodeDecodeError:return b.decode('utf-8','replace'),eos in v,False
def save(name,data):
    with (E/name).open('x',encoding='utf-8')as f:json.dump(data,f,sort_keys=True,indent=1)

T=read('runs/ed_v1060_dec17/result.json')
for f,y in T['exports'].items():
    assert sha(Path('runs/ed_v1060_dec17')/f)==y
for n in (1065,1066,1069,1070,1071,1072,1075,1076,1079,1080,1081,1082):
    assert not any('labels.json'in p or 'training.json'in p for p in read(art(n)/'proposal.json')['files'])
    if not n%2:assert not any('input.json'in p for p in read(art(n)/'proposal.json')['files'])
def docs(n,other=''):
    g=read(art(n)/'labels.json')
    return [dict(r,group=other+r['group'])for r in g]
def check(n,gold):
    guard()
    d=dict(np.load(art(n)/'packet.npz'))
    z=d['vec'];off=d['doc']
    marks=dict(np.load(art(n)/'location.npz'))
    tok=np.load(art(n+1)/'tokens.npy')
    assert len(off)==len(gold)+1 and len(tok)==len(z)and z.shape[1]==787 and tok.shape[1]==16 and np.isfinite(z).all()
    base=tok[:off[-1]].copy()
    if 'changed'in d:
        a=d['changed'];assert len(set(a))==len(a)
        assert np.array_equal(z[a,:774],z[off[-1]:,:774])
        assert np.array_equal(z[off[-1]:,774:784].argmax(1),marks['raw'][a,0])
        assert np.array_equal(z[off[-1]:,784:].argmax(1),marks['raw'][a,1])
        base[a]=tok[off[-1]:]
    else:assert off[-1]==len(tok)
    m=defaultdict(Counter);out=[]
    assert len(marks['cuts'])==off[-1]-len(gold)
    for i,r in enumerate(gold):
        if i%256==0:guard()
        l,j=map(int,off[i:i+2]);rec=m[r['group']]
        assert j-l==len(r['y'])
        aux=r.get('aux') or [[0,u[6],u[6],u[5]]for u in r['frames']]
        y=[];s0=0
        for t,w in enumerate(r['y'],l):
            text,eos,utf=decode(tok[t]);prior,pe,pu=decode(base[t])
            op,neg,state,act=aux[t-l]
            a,b,c=int(z[t,774:784].argmax()),int(z[t,784:].argmax()),int(z[t,768:774].argmax())
            match=(eos and utf and text==w)
            same=(prior==w and pe and pu)
            rec.update(n=1,exact=int(match),eos=int(eos),utf=int(utf),scope=int((a,b)==(op,neg)),status=int((2 if a else b)==state),
                       net_scope=int(tuple(marks['prior'][t])==(op,neg)),max_action_if_factual=int(a==0 and c==act),factual=int(op==0))
            if 'changed'in d:rec.update(before=int(same),gained=int(match and not same),lost=int(same and not match))
            s0+=match
            y.append([text,eos,utf,a,b,c,prior])
        rec.update(docs=1,doc_exact=int(s0==j-l))
        if 'cut'in r:
            cuts=marks['cuts'][l-i:j-i-1].astype(int).tolist()
            rec.update(cut_match=len(set(cuts)&set(r['cut'])),cuts=len(cuts))
        out.append(dict(group=r['group'],rows=y))
    return dict(m),out
g=docs(1064);b=docs(1068);h=docs(1074);f=docs(1078)
stream={};raw={}
for n,rows in [(1065,g),(1069,g+b+docs(1068,'without_')),(1071,docs(1049)),(1075,b+h),(1079,h+f),(1081,h+f+g)]:
    stream[str(n)],raw[str(n)]=check(n,rows)
s=Counter()
for r in stream['1081'].values():s.update(r)
assert s['n']==s['exact']==s['eos']==s['utf']==4176
assert all(s['n']==s['exact']for s in stream['1071'].values())
assert all(t[0]==q[-1]for a,z in zip(raw['1069'][len(g):len(g)+len(b)],raw['1075'])for t,q in zip(a['rows'],z['rows']))
assert all(t[0]==q[-1]for a,z in zip(raw['1075'][len(b):],raw['1079'])for t,q in zip(a['rows'],z['rows']))
form=read(art(1077)/'forms.json')
documents=set(read(art(1067)/'train_docs.json'))
weak=read(art(1064)/'weak.json')
assert not set(t['doc']for t in weak)&documents
c=np.load(art(1065)/'context.npz')
ctx={k:int((x==np.array([v['op']for v in weak])).sum())for k,x in c.items()}
ref=read(art(1058)/'labels.json')
different=sum(2 for r in ref['positive'] if r['aux'][0][0]!=r['aux'][1][0])
assert len(documents)==286
probe=np.load(art(1073)/'vote.npz')
ids=probe['ids'][0]
mapping=read(art(942)/'translation.json')
gold=[mapping[t][0]for t in ['serve%2:33:01::','serve%2:42:00::']]*6
assert len(ids)==16 and len(set(ids))==16
serve={k:int((ids[probe[k].argmax(1)]==gold).sum())for k in ('local0','local2','local8','actual')}
serve['weights']=[[float(v[ids==i][0])for i in gold[:2]]for v in probe['actual']]
serve['best']=ids[probe['actual'].argmax(1)].tolist()
X=probe['features']
assert np.all(X[:,:96]==X[:1,:96])and np.all(X[:,388:]==X[:1,388:])
serve['norm_delta']=[float(y)for y in np.linalg.norm(X[::2,96:384]-X[1::2,96:384],axis=1)]
keys=read(art(900)/'keys.json')['vocab']
pos=np.load(art(1067)/'prior.npz')['stats']
tr=read(art(1058)/'training.json')
assert len(tr)==8192
for n in [1064,1068,1074,1078]:
    overlap=set(read(art(n)/'input.json'))&set(r['x'] for r in tr)
    assert not overlap
P=dict(train={k:T[k]for k in ('plan_SHA','calls','rows','seeds','updates','exports','seconds')},pairs=read(E/'pairs.json'),effective_operator_edits=different,stream=stream,served=serve,total=s,weak=ctx,prior_documents=len(documents),form_count=len(form),adverb_stats={k:pos[keys.index(k)].tolist()for k in ('quietly','later','originally')})
print('audit',len(audit),'total',s,'edited',different,'cue',ctx)
print('scopes',[(k,v['n'],v['exact'],v['scope'])for k,v in stream['1081'].items() if v['scope']!=v['n']])
print('prior',[(k,r['lost'])for k,r in stream['1079'].items()if r['lost']])
guard()
if '--write' in sys.argv:
    save('raw_stream.json',raw)
    save('final_audit.json',audit)
    save('final.json',P)
    print(sha(E/'final.json'),sha(E/'final_audit.json'))
