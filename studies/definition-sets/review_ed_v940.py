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

def digest(f,h):assert sha(f)==h
digest(E/'summary.json','54112d5029c1728dce077783719bc18b4e1999677ff3192511dca09317664435')
audit=read(E/'audit.json')
for num in ['936','937','938','939']:
    q=art(num);guard();term=q/'cpu_preflight_owned/final_status.json';a=read(term)
    assert a['status']=='CPU_PREFLIGHT_PASS'and a['actual']['identity_verified']and a['exit']['all_owned_processes_gone']and a['worker_exit_code']==0
    assert sha(q/'proposal.json')==a['report']['plan_SHA']
    p=read(q/'proposal.json')
    for path,h in p['files'].items():
        guard();digest(path,h)
    if num=='939':assert {Path(k).name for k in p['files'] if k.endswith('.pt')}=={'meaning.pt','readout.pt'}
    audit[num]=dict(terminal=a['status'],gone=True,plan=sha(q/'proposal.json'),out={f.name:sha(f)for f in q.iterdir()if f.is_file()},cpu=sha(term),calls=a['report']['calls'])
import numpy as np
from data_ed_v779 import tokenizer
t=tokenizer()
A=Path('research/artifacts/ed_v937_dec17')
f=Path('research/artifacts/ed_v893_dec16/scoring.json')
assert hashlib.sha256(f.read_bytes()).hexdigest()=='6d42c9a621f4d7faa239d64ab2afc11d0fe3293f1ce2299a4f6e5782dcdcb8d7'
r=read(f)[1536:]
new=Path('research/artifacts/ed_v911_data_dec17/scoring.json')
assert hashlib.sha256(new.read_bytes()).hexdigest()=='379d0c26d13a71ebe8de03fea806c44c58f71dfd9e8cbcaf5904455fbfa14f35'
r+=read(new)
u=dict(np.load(A/'output.npz'))
arms=['base','empty','scrambled','direct','both','invert','reverse','negate']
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

f=Path("research/artifacts/ed_v939_dec17/decoded.npz")

digest(f,"23a7e23cd17d7b7e1b7cca3b624c4faceb4306bee5e3e2a74cc1699f3d484834")
digest(A/'output.npz','884ac5892727e075df76e5afe0f3185076ec1fb9f0ecfc8ce9c2970c3019df22')
Z=dict(np.load(f));v931=dict(np.load(art(931)/'output.npz'))
gold=np.array([truth(q,'both')for q in r])
assert np.array_equal(Z['normal'],u['both'])and np.array_equal(gold,Z['normal'])
for k in ['both','invert','negate','reverse']:assert np.array_equal(u[k],v931[k])and ok[k].all()
events={k:dict(n=int(v.sum()),**report(v))for k,v in masks.items()}
swaps={}
for k,j in [('time',1),('count',6),('object',7)]:
    src=Z[k+'_from'];assert np.array_equal(np.sort(src),np.arange(len(r)))
    y=gold.copy();y[:,j]=gold[src,j]
    diff=(gold!=y).any(1);match=(Z[k]==y).all(1)
    assert match.all()and np.array_equal(np.delete(Z[k],j,1),np.delete(gold,j,1))
    swaps[k]=dict(changed=int(diff.sum()),expected=int(match.sum()),correct_change=int((diff&match).sum()))
examples=read(E/'examples.json')
for item in examples:
    i=item['id'];item['packet']={k:decode(Z[k][i])for k in ('normal','time','count','object')}
    for k in ('invert','reverse','negate'):item['packet'][k]=decode(u[k][i])
summary=read(E/'summary.json')
summary['controlled']['v937']=events
summary['isolated']=dict(swap=swaps,n=len(r),verified=int(np.all(Z['normal']==gold,1).sum()),
                         longest=max(len(q['ids'])for q in r),realized_positions=int(Z['normal'].size),calls=a['report']['calls'])
# Full inverted index of learned dictionary sets, local only.
guard()
vocab=read(art(900)/'keys.json')['vocab']
g=dict(np.load(art(929)/'graph.npz'));ids=g['id'];mass=g['mass']
words=np.repeat(np.arange(len(vocab)),np.diff(g['offset']))
order=np.lexsort((words,-mass,ids));count=np.bincount(ids)
assert count.min()>=1 and len(count)==8023
with (E/'members.tsv').open('x',encoding='utf-8-sig')as out:
    out.write('group_id\tdefinition_nodes\tn_forms\thighest_memberships_word_given_form\n')
    lo=0
    for k,n in enumerate(count):
        if k%250==0:guard()
        js=order[lo:lo+min(n,20)]
        names=', '.join(vocab[words[j]]+' ('+format(mass[j],'.3f')+')' for j in js)
        out.write(f"{k}\t{g['size'][k]}\t{n}\t{names}\n")
        lo+=n
with (E/'all_results.json').open('x')as out:json.dump(summary,out,ensure_ascii=True,indent=1)
with (E/'interventions.json').open('x')as out:json.dump(examples,out,ensure_ascii=True,indent=1)
with (E/'audit_full.json').open('x')as out:json.dump(audit,out,ensure_ascii=True,indent=1)
print(swaps,sha(E/'all_results.json'))
