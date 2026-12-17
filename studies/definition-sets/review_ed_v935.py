"""V935. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_DEFINITION_SETS_20261217_evidence')
assert not E.exists()
audit={}
for num in '923 924 925 925b 926 927 928 928b 929 930 931 932 933 934'.split():
    guard();q=art(num);status=read(q/'cpu_preflight_owned/final_status.json')
    assert status['actual']['identity_verified']and status['exit']['all_owned_processes_gone']
    assert status['status']==('STOPPED' if num in ['925','928']else 'CPU_PREFLIGHT_PASS')
    prop=q/'proposal.json'
    if status['status']=='CPU_PREFLIGHT_PASS':assert sha(prop)==status['report']['plan_SHA']
    audit[num]=dict(terminal=status['status'],gone=True,plan=sha(prop),out={f.name:sha(f) for f in q.iterdir()if f.is_file()},cpu=sha(q/'cpu_preflight_owned/final_status.json'))
D=Path('runs/ed_v925b_dec17')
native=read(D/'root_terminal_native.json');status=read(D/'final_status.json');rep=read(D/'result.json')
assert status['exit']['all_owned_processes_gone']and native['remaining']==[]and native['ownerExit']==0
assert status['status']=='COMPLETE'and status['exit_code']==0 and native['sha']==rep['plan_SHA']==sha(D/'plan.json')
for k,h in rep['exports'].items():guard();assert sha(D/k)==h
audit['device']={f.name:sha(f)for f in D.iterdir() if f.is_file()}
summary=dict(contrast=read(art(926)/'metrics.json'),reciprocal=read(art('928b')/'test.json')['score'],adaptive=read(art(927)/'fit.json'),
    graph=read(art(929)/'fit.json'),natural=read(art(932)/'score.json'),extended=read(art(934)/'score.json'),form=read(art(933)/'stats.json'),
    gpu={k:rep[k]for k in ('plan_SHA','calls','updates','rows','seconds','base_updates','initial','exports')})
import numpy as np
from data_ed_v779 import tokenizer
t=tokenizer()
A=Path('research/artifacts/ed_v931_dec17')
f=Path('research/artifacts/ed_v893_dec16/scoring.json')
assert hashlib.sha256(f.read_bytes()).hexdigest()=='6d42c9a621f4d7faa239d64ab2afc11d0fe3293f1ce2299a4f6e5782dcdcb8d7'
r=read(f)[1536:]
new=Path('research/artifacts/ed_v911_data_dec17/scoring.json')
assert hashlib.sha256(new.read_bytes()).hexdigest()=='379d0c26d13a71ebe8de03fea806c44c58f71dfd9e8cbcaf5904455fbfa14f35'
r+=read(new)
u=dict(np.load(A/'output.npz'))
arms=['semantic','grammar','scrambled','direct','both','invert','reverse','negate']
def truth(v,arm):
    w=v['target'].copy()
    if arm=='invert':w[-2]={34552:35612,35612:34552}[w[-2]]
    if arm=='reverse':w[3],w[5]=w[5],w[3]
    if arm=='negate':
        if len(w)==14:assert w.pop(11)==625
        else:w.insert(11,625)
    return w+[199998]*(15-len(w))
def decode(row):return t.decode([int(i)for i in row[:row.tolist().index(199998) if 199998 in row else 15]])
ok={k:(u[k]==np.array([truth(v,k)for v in r])).all(1)for k in arms}
def report(ix):return {k:int(ok[k][ix].sum())for k in arms}


from collections import Counter
attrs=[{t.decode([v['ids'][k]]).strip()for l in v['slots']for k in l[5:]}for v in r]
masks=dict(all=np.ones(len(r),bool),old=np.arange(len(r))<1024,new=np.arange(len(r))>=1024,transfer=np.array([not w.issubset({'color','weight','shade','mass'})for w in attrs]))

assert sha(A/'output.npz')=='70fde3f3df081ea6aa1ea8069f8a9eb5749aaefb5cde311f340d9208abca3d32'
assert sha(art(930)/'output.npz')=='67d50c6ee29d882c246d23eedfef314cbaa68019a1a10999fcc6e50572fc7e05'
z=dict(np.load(art(930)/'output.npz'))
for k in ('head','values','scoped','original','selected'):assert np.array_equal(u[k],z[k])
g=read('research/artifacts/ed_v895_data_dec16/guide.json')
a0=np.load('runs/ed_v894_dec16/features.npz');x0=a0['emitted'];o0=a0['offsets']
train={t.decode([int(x0[o0[i]+j])]).strip()for i,q in enumerate(g)for slot in q['positions']for j in slot[5:]}
assert train=={'color','weight','shade','mass'}
assert len(r)==1792 and len({q['source']for q in r})==len(r)
for i,q in enumerate(r):
    assert t.decode(q['target'])==q['answer'] and decode(u['both'][i])==q['answer']
    assert 199998 in u['both'][i]
    assert (u['both'][i]!=u['invert'][i]).sum()==1
    assert (u['both'][i]!=u['reverse'][i]).sum()==2
    assert (u['both'][i]!=u['negate'][i]).any()
def score(model,keys):
    return {name:{'n':int(ix.sum()),**{k:int(np.all(model[k]==np.array([truth(v,k)for v in r]),1)[ix].sum()) for k in keys}}
        for name,ix in masks.items()}
summary['controlled']={'v930':score(z,['base','both','empty','direct','scrambled','reverse','negate','invert']),'v931':score(u,arms)}
summary['combos']=dict(Counter('+'.join(sorted(attrs[i]))for i in np.flatnonzero(masks['transfer'])))
assert sum(summary['combos'].values())==448
addresses=np.array([[loc[5] for loc in v['slots']]for v in r])
correct_site=(addresses==z['pair'][:,None]).any(1)
assert (addresses==u['sense_pair'][:,None]).any(1).all()
miss=np.flatnonzero((z['both']!=u['both']).any(1))
assert len(miss)==24 and not correct_site[miss].any() and (z['pair'][miss]+2==u['sense_pair'][miss]).all()
assert all(np.array_equal(z['both'][i,:11],u['both'][i,:11])for i in miss)
summary['moved']=int((~correct_site).sum())
examples=[dict(id=i,source=r[i]['source'],reference=r[i]['answer'],before=decode(z['both'][i]),
             **{k:decode(u[k][i])for k in arms})for i in [640,1058,1062,1123,1127,255,1023]]
T=np.load(art('915b')/'contrasts.npz')
I=np.load(art(900)/'split.npz');o=I['offsets']
a,b,c=T['triples'].T
form_id=I['ids'][o[30894]+T['index'][a]]
_,ix,n=np.unique(form_id,return_inverse=True,return_counts=True)
assert len(n)==583
def by_word(y):return np.bincount(ix.flatten(),weights=np.where(abs(y)<=1.e-6,.5,(y>0).astype('f')))/n
post=[]
for num in (932,934):
    guard()
    m=np.load(art(num)/'margins.npz')
    for key in m.files:
        assert np.isclose(by_word(m[key]).mean(),summary['natural'if num==932 else 'extended']['score']['all']['metrics'][key][0])
    post.append(by_word(m['post']))
d=post[1]-post[0];ci=np.quantile(np.random.default_rng(935).choice(d,(3000,len(d))).mean(1),[.025,.975])
summary['form_gain']=[float(d.mean()),*ci.tolist()]
guard();E.mkdir()
for k,data in [('summary',summary),('audit',audit),('examples',examples)]:
    with (E/(k+'.json')).open('x')as f:json.dump(data,f,ensure_ascii=True,indent=2)
print(summary['controlled'],summary['form_gain'],sha(E/'summary.json'))
