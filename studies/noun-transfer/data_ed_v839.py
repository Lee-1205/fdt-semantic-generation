"""V839. English diagnostic sets, training annotations and score references split at export."""
from data_ed_v779 import tokenizer
from ed_memory_v576 import Watch
from pathlib import Path
import hashlib,json,time,sys,shutil,collections,math
w=Watch();w.check(True)
assert __debug__ and shutil.disk_usage('.').free>110*2**30
enc=tokenizer().encode_ordinary
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def one(s):
    u=enc(' '+s)
    assert len(u)==1,s
    return u[0]
# Each noun is a single ordinary token including the leading space.
sets=[
('concert conference debate festival lecture seminar tournament banquet rally picnic rehearsal parade',
 'basket tray suitcase ladder backpack parcel pillow helmet lantern notebook scarf mirror'),
('ceremony gathering summit recital race hearing performance discussion contest briefing forum vigil',
 'flute lamp sack statue feather torch ball postcard hat pen microphone flag'),
('reunion gala congress demonstration celebration protest graduation presentation marathon convention screening fundraiser',
 'bucket rope doll shovel coat pencil drum candle balloon trophy tablet brush')]
# For transfer use 0 frequency in EWT-train too. Keep the same count and input length.
sets=[(l.split(),r.split())for l,r in sets]
names=sum([x+y for x,y in sets],[])
assert len(names)==len(set(names))==72 and all(len(x)==len(y)==12 for x,y in sets)
a=Path('research/artifacts/ed_v817_dec16')
assert sha(a/'gold.json')=='87a1901a80172bd2c55631a19efdabdf2fbd8722e8dd184daf9ba64722f58e51'
web=read(a/'gold.json')['rows']
freq=collections.Counter(k for r in web[:2436]for k in r['ids'])
assert not any(freq[one(x)]for x in names)
seen={r['text'].casefold()for r in web}
for v,k in [(828,'gold'),(833,'score')]:
    seen.update(x[1].casefold()for x in read(Path(f'research/artifacts/ed_v{v}_dec16/{k}.json')))
rows=[];train=[];test=[];counts=collections.Counter()
def add(g,part,text,noun='',kind=-1,obj='',mate='',sense=-1):
    ids=enc(text)
    assert text.casefold()not in seen,text
    seen.add(text.casefold())
    assert len(ids)<=500
    def at(t):
        assert ids.count(one(t))==1,(text,t)
        return ids.index(one(t))
    h=at('hold')if sense>=0 else -1
    pos=at(noun)if noun else -1
    extra=at(mate)if mate else -1
    assert all(t not in text for t in [' host ',' carry '])
    target=text if sense not in [0,1]else text.replace(' hold ',[' host ',' carry '][sense])
    tag=[h,pos,kind,extra,1-kind if mate else -1,sense,one(['host','carry'][sense])if sense in [0,1]else -1]
    if g.startswith('train'):
        assert len(test)==0
        train.append(tag)
    else:
        test.append([g,part,text,target,noun,mate,tag])
    counts[g,part]+=1
    rows.append(ids)
for p,(left,right)in enumerate(sets[:2]):
    for e,o in zip(left,right):
        for fmt in ['Someone mentioned the {}.','We discussed the {} yesterday.','I remember the {}.','They asked about the {}.','Everyone noticed the {}.','The {} was in the news.','A visitor described the {}.','We talked about the {} again.']:
            for k,x in enumerate([e,o]):add('train_noun',p,fmt.format(x),x,k)
# 384 independent noun contexts + 384 roles (16 frames per pair/sense)
for j,(e,o) in enumerate(zip(*sets[0])):
    for det in ('a','the'):
        for head in ['Lena will','We really should','They might not','I plan to','Could Lou','My friends can','My neighbor wants us to','Sam cannot']:
            for k,x in enumerate([e,o]):
                tail='?'if head=='Could Lou'else '.'
                text=f'{head} hold {det} {x}'+tail
                add('train_use',0,text,x,k,sense=k)
# 96 distractors and 96 keep cases
for j,(e,o)in enumerate(zip(*sets[0])):
    for m in range(4):
        for k,x in enumerate([e,o]):
            other=sets[0][1-k][(j+m+1)%12]
            text=[f'After discussing the {other}, June will hold the {x}.',
                  f'We may hold the {x} and mention the {other}.',
                  f'We heard about the {other}. Jules might hold a {x}.',
                  f'Lin did not hold a {x}. She described the {other}.'][m]
            add('train_noise',0,text,x,k,mate=other,sense=k)
for fmt in ['They may hold {}.','You should hold {}.','I can hold {}.','We will hold {}.']:
    for v in ['a position','a record','an opinion','a reservation','a belief','a degree','a job','the line','a stake','a seat','the title','a license']:
        add('train_keep',0,fmt.format(v),sense=2)
for fmt in ['They found a {} useful.','I noticed the {} yesterday.','We talked about a {}.','She mentioned the {}.']:
    for v in ['ticket','chair','map','piano','letter','phone','film','plan','song','garden','painting','desk']:
        add('train_other',0,fmt.format(v))
assert len(train)==960
longtext=' '.join(['Near the station two travelers were comparing the times shown on their tickets. The last train had arrived a few minutes late, so they still had enough time to find their seats.',
'A young man at the information desk took a message for his colleague. He wrote the date on an empty page, checked the spelling of her name and put the note under the window.',
'There was a bakery across the street from the station. At six the owner switched on the lights and opened the door. A woman waiting outside stepped in and ordered coffee and fresh bread.',
'The sky had been grey all morning, but the rain stopped just before noon. Several children in yellow jackets were playing in the park. Two of them were looking for a small dog that had wandered off.',
'An old woman waved from the first floor of a nearby house. A man in a green shirt walked over and pointed to a narrow path behind the building. The children followed it until they found the dog asleep under a tree.',
'By the time they returned, the sun was out again. Someone had left a newspaper on a bench beside the gate. Its pages moved in the wind, and a photograph of the harbor appeared beneath a page of local news.',
'Further down the road a bus driver was taking a break. He checked the route on his phone, ate a sandwich and went back to work. Two passengers were already waiting by the bus stop when he arrived.',
'A woman with a small child asked him about the last stop. He explained that the bus would turn at the river and continue north for another five miles before it reached the school.',
'Across the river, the lights in the school were still on. A teacher was preparing the next lesson while three students cleaned the boards and put the chairs back in place.',
'Later a neighbor came by to return some books. They spoke for a few minutes about the weather and the new library on the corner. The teacher closed the door and went home.'])
for p,(left,right)in enumerate(sets):
    for j,(e,o)in enumerate(zip(left,right)):
        for g,fmt in [('neutral','Ravi wrote about the {} in March.'),('near','Next Thursday, Noor intends to hold {}.'),('neg','Maya was told not to hold {} on Tuesday.'),('pre','Theo noted the @ before deciding to hold {}.'),('post','Will Ava hold {} after reading about the @?'),('long','Jacob wrote about the @. '+longtext+' At nine, Nora will not hold {}.')]:
            for article in (['the']if g in ('neutral','long')else ['a','the']):
                for k,x in enumerate([e,o]):
                    other=[o,e][k]
                    text=fmt.replace('@',other).format(x if g=='neutral'else ('an' if article=='a' and x[0]in 'aeiou' else article)+' '+x)
                    add(g,p,text,x,k,mate=other if '@'in fmt else '',sense=-1 if g=='neutral'else k)
        for rev in [0,1]:
            x,other=[e,o][::1-2*rev]
            add('two_clauses',p,f'At noon, Hana will hold the {x}. At five, Amir will not discuss the {other}.',x,rev,mate=other,sense=rev)
for fmt in ['Dara might hold {} in June.','The two brothers did not hold {} yesterday.']:
    for phrase in ['a patent','an office','a passport','their breath','a majority','an interest','an advantage','a share','a rank','an appointment','a monopoly','a secret']:
        add('keep',3,fmt.format(phrase),sense=2)
for stem in ['The ship had an empty hold.','The cargo was in the hold.','It had a firm hold on the branch.','She got a good hold on the rope.','A long hold delayed the call.','Our order was put on hold.']:
    add('noun_hold',3,stem,sense=2)
assert len(rows)==1782 and len(set(map(tuple,rows)))==len(rows)
assert all(not any(one(x)in r for x in sets[2][0]+sets[2][1])for r in rows[:960])
assert all(not any(one(x)in r for x in sets[1][0]+sets[1][1])for r in rows[384:960])
lens=list(map(len,rows));order=sorted(range(len(rows)),key=lens.__getitem__);n=0
while order:
    i=1
    while i<len(order) and (i+1)*lens[order[i]]<=512:i+=1
    order=order[i:];n+=1
print(len(rows),len(test),sum(lens),max(lens),n,max(lens[:960]))
if 'write'in sys.argv:
    out=Path('research/artifacts/ed_v839_dec16');w.check(True);out.mkdir()
    for name,ob in [('inputs',rows),('training',train),('score',test),('design',sets)]:
        f=out/(name+'.json')
        with f.open('x')as fp:json.dump(ob,fp)
        print(name,sha(f))
