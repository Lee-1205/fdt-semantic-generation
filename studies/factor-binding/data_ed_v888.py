"""V888. Crossed semantic attributes. English stimuli authored for this test.
All supervision and scoring are offline. No gold scope, entity or parse in the packet.
"""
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
rng=random.Random(888)
# No occurrence of either replacement in the synthetic inputs.
train_people='Dana Oscar Luke Robin Ben Grace Fred Anna May Tony Sam Rose'.split()
train_objects='coats bags blankets chairs panels doors boards hats sheets shoes frames boxes'.split()
new_people='Kira Nola Elio Tavi Zora Ivo Yara Suri Lila Nova Cleo Rina'.split()
new_objects='shawls capes tunics aprons blazers quilts scarves satchels ponchos robes beanies wraps'.split()
def signature(s):return tuple(t.encode_ordinary(' '+s))
def contains(row,seq):return any(tuple(row[j:j+len(seq)])==seq for j in range(len(row)-len(seq)+1))
for word in new_objects+new_people:
    assert not any(contains(x,signature(word))for x in web[:2006]),word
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
tr=[
'{p} asked {q} about the {a} and {b} of the {n} {o}. {q} said that in terms of the {r}, they were {z}light.',
'On {d}, {p} checked the {a} and {b} of the {n} {o}. With regard to the {r}, {q} found them {z}light.',
'The {a} and {b} of the {n} {o} came up on {d}. Speaking about the {r}, {p} told {q} the {o} were {z}light.',
'On {d}, {p} compared the {a} and {b} of the {n} {o} with {q}. As for the {r}, {p} called them {z}light.',
'{p} and {q} discussed the {a} and {b} of the {n} {o} on {d}. {p} described them as {z}light in terms of the {r}.',
'On {d}, {q} listed the {a} and {b} of the {n} {o}. {p} considered the {o} {z}light with respect to the {r}.']
# Each test frame names both people and contains a time and a quantity.
te=[
'On {d}, {p} questioned {q} about the {a} and {b} of the {n} {o}. {gap}Asked about the {r}, {q} said they were {z}light.',
'The {n} {o} drew comments about their {a} and {b} on {d}. {gap}As far as the {r} was concerned, {p} told {q} they looked {z}light.',
'On {d}, {p} sent {q} a report on the {a} and {b} of the {n} {o}. {gap}The report described them as {z}light in regard to the {r}.',
'{p} discussed the {a} and {b} of the {n} {o} with {q} on {d}. {gap}They agreed the {o} were {z}light when it came to the {r}.']
rows=[];supervised=[];seen=set();mix=[]
def add(panel,text,s=None,g=-1,bit=-1,extra=None):
    ids=t.encode_ordinary(text)
    sig=tuple(ids)
    assert sig not in history and sig not in before and sig not in seen and len(ids)<=512,text
    assert not {35612,34552}.intersection(ids)
    seen.add(sig)
    j=ids.index(4207) if s is not None else -1
    assert ids.count(4207)==1
    if panel=='fit':
        # Offline auxiliary binding annotations, no test features.
        u=[k for k,v in enumerate(ids)if v in set(map(one,['color','weight','shade','mass']))]
        r=[k for k,v in enumerate(ids)if v in set(map(one,['former','latter']))]
        assert len(u)==(0 if s is None else 2) and len(r)==int(s is not None)
        supervised.append([j,-1,-1,-1,-1]if s is None else [j,s,u[0],u[1],r[0]])
    rows.append(dict(panel=panel,text=text,site=j,label=s,group=g,bit=bit,other=extra,ids=ids))
def args(i,held):
    P,O=(new_people,new_objects)if held else(train_people,train_objects)
    return dict(p=P[i%12],q=P[(i+1+i//12%10)%12],o=O[(i*5+i//12)%12],n=(['six','nine','eleven','thirteen']if held else['two','three','four','five'])[i//2%4],d=(['Sunday','Saturday']if held else['Monday','Tuesday','Friday'])[i//3%(2 if held else 3)],z='not 'if i%2 else'')
def quad(panel,f,i,held,attributes,group,gap=''):
    a=args(i,held)
    for b in range(4):
        u,v=attributes[::(-1 if b//2 else 1)]
        r=['former','latter'][b%2]
        text=f.format(**a,a=u,b=v,r=r,gap=gap)
        # Non-time frame 0 receives an explicit time as well.
        if f==tr[0]:text='On '+a['d']+', '+text
        add(panel,text,(b//2)^(b%2),group,b,a)
for i in range(192):
    guard()
    # Six frames and both polarities for each pair of attributes.
    quad('fit',tr[(i//2)%6],i,False,[('color','weight'),('shade','weight'),('color','mass')][i//12%3],i)
negative=['{p} turned on the light for {q} on {d}.','The light above the {o} went out on {d}. {q} told {p}.','On {d}, {p} asked {q} to light the candles beside the {o}.','On {d}, {q} saw a light behind the {o}. {p} stayed outside.']
for i in range(96):add('fit',negative[i//2%4].format(**args(i,False)))
assert len(supervised)==864
for kind in ['frame','combination','synonyms','long','distractor']:
    for i in range(24):
        guard()
        gap=''
        if kind in ['long','distractor']:
            gap=' '.join(filler[(i+j)%16]for j in range(13))+' '
            if kind=='distractor':
                gap+='A separate note compared the '+['weight and color','color and weight'][i%2]+' of two curtains. Back to the original items. '
        attr=dict(frame=('color','weight'),combination=('shade','mass'),synonyms=('hue','heft'),long=('color','weight'),distractor=('color','weight'))[kind]
        quad(kind,te[i//2%4],i,True,attr,i,gap)
for i in range(24):
    k=args(i,True)
    add('preserve','On {d}, {p} asked {q} to replace the light above the {n} {o}.'.format(**k))
# Independent natural contrast without the enumeration frame or the words former/latter.
for i in range(24):
    a=args(i,True)
    for j,hint in enumerate(['under the studio lamps, almost white','on the scales, only a few grams apiece']):
        a['z']=''
        add('implicit',('On {d}, {p} told {q} the {n} {o} were light '+hint+'.').format(**a),j,i,j,a)
# One-variable changes to the same statement, plus two independent light decisions in the same row.
for kind in ['neg','roles','quantity','time']:
    for i in range(24):
        for bit in range(4):
            r=rows[864+4*i+bit]
            a=r['other'].copy()
            if kind=='neg':a['z']=''if a['z']else 'not '
            if kind=='roles':a['p'],a['q']=a['q'],a['p']
            if kind=='quantity':a['n']='seven'
            if kind=='time':a['d']='Wednesday'
            frame=te[i//2%4]
            u,v=['color','weight'][::(-1 if bit//2 else 1)]
            text=frame.format(**a,a=u,b=v,r=['former','latter'][bit%2],gap='')
            add(kind,text,r['label'],i,bit,a)
for i in range(24):
    for bit in range(4):
        r=rows[864+4*i+bit];other=rows[864+4*((i+5)%24)+(bit^1)]
        text=r['text']+' '+other['text']
        ids=t.encode_ordinary(text)
        at=[k for k,x in enumerate(ids) if x==4207]
        assert len(at)==2 and tuple(ids) not in seen and tuple(ids) not in history and tuple(ids) not in before
        seen.add(tuple(ids))
        rows.append(dict(panel='dual',text=text,site=at[0],label=r['label'],site2=at[1],label2=other['label'],group=i,bit=bit,ids=ids))
for k in new_people+new_objects:
    assert not any(contains(x['ids'],signature(k)) for x in rows[:864])
for k in ['hue','heft']:
    assert not any(contains(x['ids'],signature(k)) for x in rows[:864])
info={}
print('unseen types vs pretraining', [word for word in new_objects+new_people if len(signature(word))==1 and not np.any(b==signature(word)[0])])
for k in dict.fromkeys(x['panel']for x in rows):
    r=[x for x in rows if x['panel']==k];lens=[len(x['ids'])for x in r]
    info[k]=[len(r),sum(lens),min(lens),max(lens)]
data=[x['ids']for x in rows]
lens=list(map(len,data));order=sorted(range(len(data)),key=lens.__getitem__)
calls=0;groups=0
i=0
while i<len(order):
    j=i+1
    while j<len(order)and lens[order[j]]*(j-i+1)<=512:j+=1
    calls+=3+(sum(lens[u] for u in order[i:j])+63)//64;groups+=1;i=j
print(info,len(data),sum(lens),groups,calls)
guard()
if sys.argv[1:]==['save']:
    dest=root/'ed_v888_dec16'
    dest.mkdir(exist_ok=False)
    for n,u in dict(inputs=data,loss=supervised,scoring=rows,meta=info).items():
        f=dest/(n+'.json')
        with f.open('x')as fp:json.dump(u,fp)
        print(n,sha(f))
