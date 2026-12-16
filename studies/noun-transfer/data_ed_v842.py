"""V842. Variable spans, training annotations and score references split at export."""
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

prior=Path('research/artifacts/ed_v839_dec16')
old=read(prior/'inputs.json')
dec=tokenizer().decode
seen.update(dec(x).casefold()for x in old)
for i,(e,o)in enumerate(zip(*sets[0])):
    for det in ['a','the']:
        for j in range(8):
            for k,x in enumerate([e,o]):
                other=sets[0][1-k][(i+2*j+1)%12]
                text=[f'We could hold {det} small {x} soon.',
                      f'Felix does not want to hold {det} {x} in May.',
                      f'Elle will hold {det} very large {x} next year.',
                      f'Will my cousin hold {det} new {x} for us?',
                      f'My colleagues might hold {det} {x} at home.',
                      f'I think they can hold {det} rather unusual {x}.',
                      f'Mia wants to hold {det} {x} while we talk about the {other}.',
                      f'No one saw the {other}. Dean asked us to hold {det} second {x}.'][j]
                add('train_role',0,text,x,k,mate=other if j>=6 else '',sense=k)
for i,(e,o)in enumerate(zip(*sets[0])):
    for j in range(4):
        for k,x in enumerate([e,o]):
            q=sets[0][1-k][(i+j+2)%12]
            text=[f'A child asked about the {q}, but we agreed to hold the {x} next week.',
                  f'At seven, Mary will hold the second {x}. A teacher mentioned the {q}.',
                  f'Lee read about a {q} and promised to hold a small {x} at noon.',
                  f'Although we saw the {q} here, I will not hold the new {x} tomorrow.'][j]
            add('train_noise',0,text,x,k,mate=q,sense=k)
for fmt in ['Lin may hold {} in May.','I would like to hold {} soon.','He did not hold {} yesterday.','Can Vera hold {}?']:
    for v in ['that view','a permit','this job','a qualification','an account','the advantage','a firm belief','the lead','that title','an objection','a contract','a professional license']:
        add('train_keep',0,fmt.format(v),sense=2)
for fmt in ['They saw the {}.','I asked about the {} again.','The {} was mentioned on TV.','Did we discuss the {}?']:
    for v in ['meeting place','tree','dog','station','office','bus','boat','kitchen','journey','train','road','elevator']:
        add('train_other',0,fmt.format(v))
assert len(train)==576
# The following evaluation nouns do not appear alongside hold in this branch training set.
# Same two nouns in reverse order, no article cue, different offsets; include long background after the second clause as well.
contexts=[
'In the middle of the night a traveling painter got off the train and crossed the river. There was no traffic on the highway. He waited for a taxi, but none came. Eventually he called a friend who lived nearby and asked for a ride home.',
'Two visitors had been in the shop earlier. The owner had forgotten to put out the usual sign, so the visitors thought the shop was closed. A little girl pointed to the lights inside. When the owner opened the door the two visitors went in.',
'Nobody at the front desk had a copy of the key. It was cold, so we waited inside the building until the manager came back from lunch. I checked my watch and counted the people in line. We were fourth from the front.',
'A few days later the librarian showed us a small collection of maps. Each one showed a different part of the island. There were blue lines for rivers and grey dots for farms. Most of the roads had changed over the years.',
'There was an orange tree behind the house. My grandfather used to sit beneath it on hot summer days and tell us stories. One afternoon he showed us a photograph of his childhood home. A young girl was sitting on the front steps.',
'On their way to the city the musicians stopped beside a stream. There were fish in the clear water and bright yellow flowers on the bank. One of the musicians took a photograph to send to his family. They arrived at the theater before dark.',
'The crowd began to leave just before sunset. A couple of friends stayed behind to help clean up. The streets were quiet again when they finished. An old man on the steps of the library waved as they passed by.',
'A new family moved into the house across the street last spring. We knew their daughter from school. She and her brother would sometimes walk with us to the beach after dinner, even when the wind was cold.'
]
for p in [1,2]:
    for i,(e,o)in enumerate(zip(*sets[p])):
        for g in ['mod','front','tail','far','relative','reversed']:
            for k,x in enumerate([e,o]):
                q=[o,e][k]
                bg=' '.join(contexts[i%8:]+contexts[:i%8])
                text=dict(mod=f'On Sunday, Finn may hold the unusual {x} at four.',
                   front=f'Reading about the {q} did not stop Blair from agreeing to hold the {x}.',
                   tail=f'Yara will hold the {x} before discussing the {q} on Monday.',
                   far=f'Jo saw the {q}. '+bg+f' At five, Iris will not hold the very small {x}.',
                   relative=f'The {x} that Morgan will hold on Friday was mentioned after the {q}.',
                   reversed=f'They saw the {q} near the school where Robin intends to hold the next {x}.')[g]
                add(g,p,text,x,k,mate=q if g!='mod'else '',sense=k)
for s in ['Hugo will hold a valid visa next year.','Mona did not hold any shares at the time.','Does this box hold enough water?','We might hold a seat for the last guest.','Does the theory hold under stress?','The plane was put on hold for a while.','We agreed to hold off until Friday.','They will hold on to the rail.','Will that price hold until next month?','She wants to hold back the tears.','A ticket was on hold for Ana.','The crew went down to the hold.']:
    add('other',3,s,sense=2)
assert len(rows)==876
allseen=set(one(t)for pair in sets[1:]for lst in pair for t in lst)
assert not any(allseen.intersection(x)for x in rows[:576])
lens=list(map(len,rows));print(len(rows),max(lens),max(lens[:576]),sum(lens),collections.Counter(x[1]-x[0]for x in train[:480]))
def groups(lengths,cap):
    ids=sorted(lengths);nt=0
    while ids:
        i=1
        while i<len(ids) and (i+1)*ids[i]<=cap:i+=1
        ids=ids[i:];nt+=1
    return nt
print(groups(lens,512),groups(lens,1024),groups(list(map(len,old))+lens,1024))
if 'write'in sys.argv:
    out=Path('research/artifacts/ed_v842_dec16');w.check(True);out.mkdir()
    for name,ob in [('inputs',rows),('training',train),('score',test)]:
        f=out/(name+'.json')
        with f.open('x')as fp:json.dump(ob,fp)
        print(name,sha(f))