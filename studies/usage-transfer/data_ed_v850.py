"""V850. Build usage contexts and an unseen noun panel. No context exemplar lookup at inference."""
import collections,random,sys,json,hashlib,shutil
from pathlib import Path
from ed_memory_v576 import Watch
from data_ed_v779 import tokenizer
w=Watch();w.check(True)
assert __debug__ and shutil.disk_usage('.').free>110*2**30
tok=tokenizer()
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def one(s):
    b=tok.encode_ordinary(' '+s)
    assert len(b)==1,s
    return b[0]
assert sha(a(839)/'inputs.json')=='6884741cf486b38ed43fadecca88b52a82d93f6f0767352ee47d6c74c717e914'
assert sha(a(842)/'inputs.json')=='d33a79f5d960f7e3335c9223b39c30d0584b397444005354814777a493340c09'
old=read(a(839)/'inputs.json')
var=read(a(842)/'inputs.json')
seen=set(map(tuple,old+var))
names=read(a(839)/'design.json')
fresh=['auction exhibition trial election premiere interview symposium carnival'.split(),
       'vase violin jacket necklace envelope toy mug broom'.split()]
vocab=[n for x in names+[fresh]for y in x for n in y]
assert len(set(vocab))==88
web=read(a(817)/'gold.json')['rows'][:2436]
web_ids={t for r in web for t in r['ids']}
assert all(one(n)not in web_ids for n in vocab)
assert all(one(n)not in r for r in var[:576] for pair in names[1:]+[fresh] for group in pair for n in group)
assert all(one(n)not in r for r in old+var for group in fresh for n in group)
# 6 diagnostic and 2 shared predicates per word, selected from two pools.
pools=['attend postpone organize schedule cancel announce promote plan'.split(),
       'lift unpack weigh wrap store borrow inspect pack'.split()]
shared=['mention','describe','see','remember']
frames=['We may {} the {}.','I wanted to {} the {} yesterday.','Could they {} the {} next week?',
        'She asked us to {} the {}.', 'You can {} the {} tomorrow.', 'Does he want to {} the {}?',
        'I forgot to {} the {}.', 'We have time to {} the {}.']
assert len(set(map(one,pools[0]+pools[1]+shared)))==20
rows=[];group=[];score=[];control=[]
def add(x):
    row=tok.encode_ordinary(x)
    assert tuple(row) not in seen,x
    seen.add(tuple(row))
    rows.append(row)
    return row
# D is a fresh held combination. No test labels or target positions in the exposure file.
pairs=list(zip(*names[0]))+list(zip(*names[1]))+list(zip(*fresh))
for b,(first,second)in enumerate(pairs):
    for m,n in enumerate((first,second)):
        used=[pools[m][(b+3*i)%8]for i in range(6)]+[shared[(b+i)%4] for i in range(2)]
        for i,verb in enumerate(used):
            rr=add(frames[i].format(verb,n))
            assert rr.count(one(n))==rr.count(one(verb))==1
            group.append([rr.index(one(verb)),rr.index(one(n))])

assert len(group)==512
# The null keeps every surface count. Swap exactly three of the six contexts within each B/D noun pair.
control=list(range(512))
for b in range(12,32):
    for i in random.Random(8763+b).sample(range(6),3):
        u=16*b+i
        control[u],control[u+8]=control[u+8],control[u]
assert sorted(control)==list(range(512))
# Each exchanged object is a single-token noun, and no context label belongs to that object.
for i,j in enumerate(control):
    assert group[i]==group[j] and len(rows[i])==len(rows[j])
    assert all(r==s for k,(r,s)in enumerate(zip(rows[i],rows[j])) if k not in group[i])
assert not any(one(n)in row for y in names[2]for n in y for row in rows)
assert all(one('hold')not in row and one('host')not in row and one('carry')not in row for row in rows)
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
for m,(e,o) in enumerate(zip(*fresh)):
    for t in ['neutral','simple','negative','pre','post','relative','time','quantity','reverse','long','sequence']:
        for k,x in enumerate((e,o)):
            y=[o,e][k]
            bg=' '.join(contexts[m:]+contexts[:m])
            txt=dict(neutral=f'Ann remembered the {x} later.',simple=f'On Wednesday, Jay will hold the {x}.',
                negative=f'Sonia will not hold the {x} at noon.',
                pre=f'The note mentioned the {y}, but Omar will hold the {x}.',
                post=f'Will Lina hold the {x} after looking at the {y}?',
                relative=f'The {x} that Amy plans to hold tomorrow was mentioned before the {y}.',
                time=f'After 7 pm, Neil may hold the {x} for two hours.',
                quantity=f'Three colleagues expect Jo to hold the {x} in room 42.',
                reverse=f'Rita told Blaine to hold the {x}. Blaine did not tell Rita to hold the {y}.',
                long=f'Chen wrote about the {y}. '+bg+f' At ten, Rosa will not hold the {x}.',
                sequence=f'Blaine told Rita to hold the {x}. Rita did not tell Blaine to hold the {y}.')[t]
            item=add(txt)
            js=[item.index(one(x))]
            if t in ('reverse','sequence'):js.append(item.index(one(y)))
            edits=[i for i,u in enumerate(item)if u==one('hold')]
            ys=([k,1-k]if len(js)>1 else [k])
            expected=item.copy()
            for g,sense in zip(edits,ys):expected[g]=one(['host','carry'][sense])
            assert len(edits)==(0 if t=='neutral' else len(js))
            score.append([t,txt,tok.decode(expected),js,edits,ys])
assert len(rows)==688 and len(score)==176
def batches(L,cap):
    count=0
    L=sorted(L)
    while L:
        i=1
        while i<len(L) and (i+1)*L[i]<=cap:i+=1
        L=L[i:];count+=1
    return count
def summary(rows):
    lens=list(map(len,rows))
    print(len(rows),sum(lens),max(lens),batches(lens,512),batches(lens,1024))
summary(rows)
summary(old+var+rows[512:])
if 'write'in sys.argv:
    out=a(850);w.check();out.mkdir()
    for filename,ob in [('inputs',rows),('pairs',group),('shuffle',control),('score',score)]:
        f=out/(filename+'.json')
        with f.open('x')as stream:json.dump(ob,stream)
        print(filename,sha(f))
