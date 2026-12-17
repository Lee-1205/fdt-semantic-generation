"""V911. Pre-register new participant groups, unseen English surfaces, distractors and gap length."""
from pathlib import Path
import json,hashlib,sys,random,time,shutil,collections
from ed_memory_v576 import Watch
from data_ed_v779 import tokenizer
w=Watch();w.check(True);st=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-st<80 and shutil.disk_usage('.').free>110*2**30
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
import numpy as np
root=Path('research/artifacts')
old=root/'ed_v881_dec16'
t=tokenizer()
assert sha(old/'inputs.json')=='78803309ebb0eb6200b74084c4d9187a14c247937b8fc94fc91bc9f0872eaf1d'
a=root/'ed_v784c_dec16/train.npy'
assert sha(a)=='7faaeda212550949963c895a7c118a5a2cc3c0e82e7c4a873260f98d85c34dc4'
b=np.load(a,mmap_mode='r')[:,:,0]
history=set(tuple(x[x>=0].tolist())for x in b)
web=read(old/'inputs.json')
before=set(map(tuple,web))
base_words=set(z for x in web[:2006] for z in x)
def one(k):
    ids=t.encode_ordinary(' '+k)
    assert len(ids)==1,k
    return ids[0]
assert [one(k) for k in ['light','pale','lightweight']]==[4207,35612,34552]
filler=[
'The workshop had opened early after a week of rain. People gathered around the long table near the window.',
'Two visitors waited for a receipt while the manager checked the calendar. The door stayed open for the afternoon.',
'A clerk moved three folders from the front desk to a cabinet. Nobody knew who had left them there.',
'The chairs in the hall had been moved to make room for another class. Several members arrived before noon.',
'There was an old map on the far wall. Its edges had curled up and the main road had been drawn twice.',
'The owner came back from lunch. A parcel sat on the counter under a pile of unopened letters.',
'The kettle was boiling again. A painter left a cup by the sink and returned to the studio.',
'Across the street a driver was looking for a place to park. The last train had already left the station.',
'By the time the bell rang, people on the stairs were talking about a new cafe. They planned to go there later.',
'The gate beside the park was locked. Someone left a message at the desk and waited by the phone.',
'At the end of the corridor, two brothers were fixing a shelf. Each had brought a small bag of tools.',
'The customer nearest the door came in on a bicycle. She looked at a catalog and paid for the delivery.',
'Someone found a broken key under a bench. An assistant wrote down the date and put the key in a drawer.',
'Several families had rented rooms nearby. A little boy waved from an upstairs window.',
'The clock on the wall was five minutes slow. Two office workers checked it and went back to their seats.',
'Everyone took a short break. One of the visitors found a quiet spot near the garden and read a book.']


rng=random.Random(911)
people='Nina Felix Kate Oliver Laura Roy Hugh Dan Joyce Mel Jack Rose Irene Todd Fred Julia Grace Hazel Abel Lucy Sam Noel Carla Clara Greg Keith Ann Carl Jake Lee Louis Martin Vera Jill Leon Ian Mark Joy Alan'.split()
things='towels boots wallets curtains tables cups carpets pots plates sweaters masks stools sofas cushions bottles clocks dresses keys desks trays dishes shelves candles benches paintings statues notebooks pencils brushes toys'.split()
oldrows=read(root/'ed_v893_dec16/inputs.json')
before.update(map(tuple,oldrows))
assert not set(map(one,people+things)) & {k for row in oldrows[:1536]for k in row}
days='Monday Tuesday Thursday Friday Wednesday Saturday Sunday'.split()
nums='two three four five six seven eight'.split()
frames=[
'On {d}, {p} showed {q} {n} {o} and discussed their {a} and {b}.',
'During the sale on {d}, {p} showed {n} {o} to {q}, discussing their {a} and {b}.',
'At the fair, {q} was shown {n} {o} by {p} on {d}. They discussed the {a} and {b}.',
'At the shop on {d}, {p} showed {q} {n} {o}. They compared the {a} and {b}.',
'In a display on {d}, {q} was shown {n} {o} by {p}, with a focus on {a} and {b}.',
'In the hall, {p} showed {n} {o} to {q} on {d}. They talked about the {a} and {b} twice.',
'At noon on {d}, {p} showed {q} {n} {o}, noting both their {a} and {b}.',
'At noon on {d}, {p} showed {q} {n} {o}. The issue was their {a} and {b}.']
asks=[
'As for the {o}, the description said they were{z} light with respect to the {r}.',
'Regarding the {o}, a visitor called them{z} light in terms of the {r}.',
'For the {o}, the {r} was described as{z} light.',
'In the case of the {o}, the {r} was judged to be{z} light.',
'Asked about the {o}, the curator said they were{z} light with regard to the {r}.']

frames.extend(['At a preview on {d}, {q} was shown {n} {o} by {p}. The two talked about their {a} and {b}.',
'In the gallery, {p} showed {n} {o} to {q} on {d}. They considered the {a} and {b}.',
'Before leaving on {d}, {p} showed {q} {n} {o} and went over their {a} and {b}.',
'{p} showed {q} {n} {o} on {d}. They compared the {a} and {b}.'])
asks.append('When asked about the {o}, the clerk said they were{z} light in relation to the {r}.')
rows=[];seen=set()
def block(name,i,facts,f,question,adjs,fill='',reverse=False,mix=False):
    assert len(facts)==2
    for flag in range(8):
        # Change object reference, former/latter, polarity independently.
        pick=flag&1;ref=(flag>>1)&1;neg=flag>>2
        specs=[];sent=[];sp=[]
        for j,ev in enumerate(facts):
            ev=dict(ev)
            if reverse:ev['p'],ev['q']=ev['q'],ev['p']
            if name=='time':ev['d']=facts[1-j]['d']
            if name=='count':ev['n']=facts[1-j]['n']
            first=(i%2)^(j and not mix)^(name=='flipped')^(name=='reorder')^(name=='same' and j==1)
            u,v=adjs[j][::(-1 if first else 1)]
            s=frames[f[j]].format(**ev,a=u,b=v)
            specs.append(dict(**ev,a=u,b=v,first=first))
            sent.append(s)
        e=specs[pick]
        phrase=asks[question].format(o=e['o'],r=['former','latter'][ref],z=' not'if neg else'')
        text=' '.join([sent[0]]+([fill]if name in ('gap','outside')else[])+[sent[1]]+([fill]if fill and name not in ('gap','outside') else[])+[phrase])
        ids=t.encode_ordinary(text);L=len(ids)
        y=e['first']^ref
        answer='On {d}, {p} showed {q} {n} {o}. They were'.format(**e)+(' not'if neg else'')+[' pale.',' lightweight.'][y]
        out=t.encode_ordinary(answer)
        assert len(out)==13+neg and L<=512 and not {35612,34552}.intersection(ids)
        assert tuple(ids)not in seen and tuple(ids)not in history and tuple(ids)not in before
        seen.add(tuple(ids))
        for j,ev in enumerate(specs):
            left=len(t.encode_ordinary(sent[0]+(' '+fill if name in ('gap','outside') else ''))) if j else 0
            right=len(t.encode_ordinary(' '.join(sent[:j+1]))) if not (name in ('gap','outside') and j)else len(t.encode_ordinary(sent[0]+' '+fill+' '+sent[1]))
            sp.append([ids.index(one(ev[k]),left,right)for k in ['d','p','q','n','o','a','b']])
        k=len(t.encode_ordinary(text[:-len(phrase)-1]))
        q=ids.index(one(e['o']),k)
        r=ids.index(one(['former','latter'][ref]),k)
        site=ids.index(one('light'),k)
        assert r!=q and ids.count(one(e['o']))==2
        row=dict(panel=name,group=i,flag=flag,source=text,answer=answer,target=out,slots=sp,selector=q,ref=r,site=site,
                 attributes=[u['first']for u in specs],ids=ids)
        rows.append(row)

for i in range(12):
    guard()
    pp=rng.sample(people,4);oo=things[2*i:2*i+2];dd=rng.sample(days,2);nn=rng.sample(nums,2)
    facts=[dict(p=pp[2*j],q=pp[2*j+1],o=oo[j],d=dd[j],n=nn[j])for j in [0,1]]
    for name,layout,question,words in [('active',0,0,['color','weight']),('swap',0,0,['color','weight']),
       ('passive',8,0,['color','weight']),('prep',9,0,['color','weight']),
       ('lexical',10,0,['tint','heft']),('cross',8,5,['colour','heft']),
       ('outside',8,5,['colour','heft']),('gap',8,5,['colour','heft'])]:
        fill=''
        if name in ('gap','outside'):fill='The guests did not agree. The store was not open.' 
        if name=='gap':fill+=' '+' '.join(filler[i:]+filler[:i])
        block(name,i,facts,[layout]*2,question,[words,words],fill,reverse=(name=='swap'))
assert len(rows)==768
a=[r['ids']for r in rows];lens=list(map(len,a))
ix=sorted(range(len(a)),key=lens.__getitem__)
calls=0;packs=0
while ix:
    n=1
    while n<len(ix) and (n+1)*lens[ix[n]]<=512:n+=1
    calls+=3+(sum(lens[j]for j in ix[:n])+63)//64;packs+=1;ix=ix[n:]
y=root/'ed_v911_data_dec17'
y.mkdir()
for k,v in [('inputs',a),('scoring',rows)]:
    f=y/(k+'.json')
    with f.open('x')as fp:json.dump(v,fp)
    print(k,sha(f))
print('n,sum,max,pack,calls',len(rows),sum(lens),max(lens),packs,calls)
