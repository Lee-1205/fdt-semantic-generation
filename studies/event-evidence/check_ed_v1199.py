"""V1199. Finite grammatical contrast set for training, plus separate name, object, polarity, long context and negative controls."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)







# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



from collections import Counter
import itertools
rng=np.random.default_rng(1199)
hist=set();seen=set()
for ver,key in [(1093,'train_words'),(1157,'source'),(1170,'source'),(1178,'source'),(1186,'source'),(1195,'source')]:
    guard()
    part=read(ver,key);hist.update(tuple(x.lower() for x in w) for w in part)
    seen.update(u.lower()for w in part for u in w)
    if ver==1093:train=set(seen)
roots=set(read(1096,'roots'))
people='John Mark Tom Peter Ryan George Mike James Sarah Bob Rob William Anna Maria Dan Jack Ray Ben Chris Joe Larry David Paul Nick'.split()
held='Jude Violet Julius Raven Maya Tommy Sophie Belle Stella Elijah Lawrence Jessica Connie Ellen Nan Ross Winston Jo'.split()
novel='accordion harmonica ladle screwdriver kayak canoe portrait blouse mattress zipper closet locker microscope padlock tripod wreath trumpet necklace flute postcard radish kiwi plum wristwatch'.split()
assert all(w.lower()in train&roots for w in people)
assert all(w.lower()in roots-seen for w in held+novel)
def put(seq,s,v,b,pos,typ,group):
    seq=seq.copy()
    seq[0]=seq[0].capitalize()
    p=tuple(x.lower()for x in seq)
    if p in hist or p in used:return
    used.add(p)
    rows.append(seq);ev=[]
    if v is not None:
        ev=[dict(head=[s,v,b],attributes={str(i):i for i in range(len(p)-1)},expect=list(p[:-1]))]
    targets.append(dict(base=group,variant=typ+str(pos),events=ev,group='contrast'))

# Fit only on a fixed set of common training vocabulary. No evaluation examples
# or vocabulary statistics from a new test set are used to label these rows.
prior_hist=hist;hist={tuple(v.lower()for v in s)for s in read(1093,'train_words')}
rows=[];targets=[];used=set()
pairs='close/door hold/card repeat/question save/file repair/phone pay/price read/report visit/park prepare/meal lose/game change/order see/house build/table answer/question sell/car accept/offer sign/record check/price serve/meal choose/book'.split()
for i in range(480):
    guard()
    subject=people[(7*i+i//8)%24];peer=people[(7*i+i//8+11)%24]
    v,obj=pairs[(i*7+i//5+i//17)%len(pairs)].split('/')
    h=[[],['why'],['when']][(i//2+i//7)%3];aux=['could','will','can','should'][i%4]
    for n in range(2):
        before=h+[aux,subject]+['not']*n
        for kind,tail in [('item',[v,'the',obj]),('other',[['call','meet','hear','thank','see'][i%5],peer])]:
            put(before+tail+['?'],len(h)+1,len(before),len(before)+len(tail)-1,n,kind,i)
        # No direct object. Include temporal bare nouns, prepositional complements and copulas.
        stem=['sleep','talk','work','go','speak','smile'][i%6]
        put(before+[stem]+[['today'],['in','the','room'],[],['at','the','meeting']][i//3%4]+['?'],None,None,None,n,'intr',i)
        put(before+['be','the',['driver','teacher','owner','doctor'][i%4],'?'],None,None,None,n,'cop',i)
        put([subject,aux]+['not']*n+[v,'the',obj,'.'],0,2+n,4+n,n,'declarative',i)
assert used.isdisjoint(prior_hist)
assert not set(u.lower()for s in rows for u in s)-train
assert len(rows)==3890
data=dict(train_rows=len(rows),train_events=sum(bool(t['events'])for t in targets),train_tokens=sum(map(len,rows)))
record('fit_source',rows);record('fit_targets',targets)
hist=prior_hist|used
# Same people and objects are never admitted to fitting. Include withheld modals,
# unseen modifier position, quantity, temporal adverbs, swapped arguments,
# no-verb controls, and the same clauses in short and long form.
rows=[];targets=[];used=set()
for i in range(144):
    guard()
    a=held[i%18];b=held[(i+1+i//18)%18];o=novel[(i*5+i//24)%24]
    verb=['notice','touch','keep','find','replace','use','hide','bring'][i//18]
    h=[['where'],['how'],[]][(i//9+i)%3]
    aux=['would','might','must','can'][i//3%4]
    for neg in range(2):
        lead=h+[aux,a]+['not']*neg
        tail=[verb,'the',o,'?']
        put(lead+tail,len(h)+1,len(lead),len(lead)+2,neg,'novel',i)
        put(lead+['still']+tail,len(h)+1,len(lead)+1,len(lead)+3,neg,'adverb',i)
        put(lead+['arrive','at','the','station','?'],None,None,None,neg,'preposition',i)
        put(lead+['wait','tomorrow','?'],None,None,None,neg,'intransitive',i)
        put(lead+['be','the','winner','?'],None,None,None,neg,'copula',i)
        x,y=(a,b) if not neg else (b,a)
        hverb=['support','warn','trust','help','greet','protect','invite','follow'][i//18]
        put(h+[aux,x,hverb,y,'?'],len(h)+1,len(h)+2,len(h)+3,neg,'reverse',i)
        put([a,aux,'count',['three','eight'][neg],(o[:-1]+'ies' if o.endswith('y') else o+'es' if o.endswith(('ch','s','sh','x')) else o+'s'),'.'],0,2,4,neg,'quantity',i)
        put([a,aux,verb,'the',o,['today','tomorrow'][neg],'.'],0,2,4,neg,'time',i)
    put(['the',o,'and','the',novel[(i*5+i//24+1)%24],'.'],None,None,None,0,'fragment',i)
    put(['the',['order','record','report','answer','request','change'][i//18%6],'for',a,'.'],None,None,None,0,'homograph',i)
# Controlled long conjugations with common words, new participants and separate history repeats.
def clause(j):
    return [held[j%18],['will','could','would'][j//5%3]]+['not']*(j%2)+[['read','buy','send','check','write'][j//18%5],'the',['letter','book','report','card','file'][j//18%5],['today','tomorrow'][j//3%2]]
def multi(ids,label,k):
    chunks=[];events=[]
    for j in ids:
        if chunks:chunks.append('and')
        at=len(chunks);part=clause(j)
        chunks.extend(part)
        events.append(dict(head=[at,at+2+j%2,at+4+j%2],attributes={str(i):i for i in range(at,len(chunks))},expect=[v.lower()for v in part]))
    rows.append(chunks+['.']);targets.append(dict(group='long',base=k,variant=label,events=events))
for i in range(90):multi([i],'isolated',i)
for j in range(4):multi([(17*i+13*j)%90 for i in range(96)],'chain',j)
for j in range(18):
    for t in range(2):
        multi([(j+1+t*23)%90],'history'+str(t),j)
        multi([j],'repeat'+str(t),j)
assert all(tuple(v.lower()for v in w)not in hist for w in rows)
data.update(eval_rows=len(rows),unique=len(set(map(tuple,rows))),eval_tokens=sum(map(len,rows)),max_tokens=max(map(len,rows)),eval_events=sum(len(t['events'])for t in targets),
           families=dict(Counter(t['variant']for t in targets)),controls=sum(not t['events']for t in targets))
assert len(rows)==2386 and data["controls"]==780 and data["eval_events"]==1986
record('source',rows);record('targets',targets);record('stats',data)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
