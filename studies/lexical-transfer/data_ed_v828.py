"""V828. Author-controlled lexical alternatives. Training and scoring only; no runtime dictionary."""
from pathlib import Path
from data_ed_v779 import tokenizer
from collections import defaultdict,Counter
from ed_memory_v576 import Watch
import json,hashlib,itertools,random,shutil
P=Path.cwd()
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
spec="""run|manage|jog|a bakery;a hotel;a shop;an agency;a business;a company;a club;a school;a factory;a theater;a laboratory;a newspaper|along the canal;up the hill;around the lake;in the park;down the trail;through the woods;on the beach;across the bridge;past the station;behind the gym;beside the river;toward the lighthouse
hold|host|carry|a meeting;a party;a conference;an exhibition;a concert;a ceremony;a reception;a debate;a festival;a workshop;a banquet;a seminar|the bag;the heavy box;the baby;the suitcase;the camera;the basket;the tray;the groceries;the backpack;the ladder;the umbrella;the parcel
see|spot|understand|a whale;a ship;a red kite;a bird;the train;a plane;a deer;a fox;the yellow balloon;the mountain peak;a distant sail;a tiny star|why he left;how it works;what they mean;why she agreed;how you solved it;why the plan failed;what we need;how they did it;why the engine stalled;how she escaped;what the judge meant;why he objected
get|receive|become|a letter;a refund;a gift;an email;a message;an award;an invitation;a package;a receipt;an apology;a medal;a scholarship|angry;tired;busy;hungry;nervous;ill;impatient;sick;sleepy;confused;restless;lonely
draw|sketch|attract|a portrait;a map;a picture;a diagram;a cartoon;a landscape;a face;a flower;a floor plan;a silhouette;a dragon;a castle|a crowd;attention;a large audience;visitors;more customers;new members;investors;many tourists;international interest;donations;more viewers;new subscribers
raise|lift|increase|the flag;the curtain;the lid;the gate;the barrier;the blinds;the anchor;the heavy box;the trophy;the lantern;the platform;the roof beam|the price;the rent;the fee;the salary;the budget;the tax;the rate;the limit;the minimum wage;the fare;the penalty;the allowance
save|rescue|store|the swimmer;a child;the injured dog;the trapped miners;the passengers;the kitten;the drowning man;the lost hikers;the wounded pilot;the stranded tourists;the orphaned bear;the missing climber|the file;the document;the image;the video;the data;the photo;the recording;the password;the spreadsheet;the backup;the screenshot;the draft
call|telephone|name|the doctor;my sister;the police;the office;his mother;the hotel;the bank;our lawyer;a taxi driver;the plumber;their landlord;our neighbor|the puppy Max;the boat Dawn;the robot Jack;the cat Sam;the team Phoenix;the town Hope;the band Echo;the island Pearl;the project Orion;the horse Thunder;the cafe Iris;the village Haven
drop|lower|abandon|the price;the fee;the rent;the rate;the cost;the volume;the temperature;the speed;the tax;the fare;the minimum age;the asking price|the case;the plan;the idea;the project;the proposal;the lawsuit;the appeal;the investigation;the claim;the campaign;the strategy;the objection
pick|choose|gather|a winner;a date;a name;a team;a color;a leader;a seat;a number;a candidate;a destination;a password;a topic|ripe apples;wild berries;fresh flowers;red roses;ripe strawberries;some grapes;green beans;fresh peaches;wild mushrooms;some cherries;ripe lemons;fresh herbs"""
prefix=['I will','We can','They might','You should','Alex plans to','Would you','I may not','They want to']
novel=['Unless it rains, Kira and Joel intend to','At noon, Nora decided not to','Do you expect Omar to','The two visitors were asked to']
def make():
    w=Watch();w.check(True)
    tok=tokenizer()
    old=P/'research/artifacts/ed_v817_dec16'
    assert sha(old/'gold.json')=='87a1901a80172bd2c55631a19efdabdf2fbd8722e8dd184daf9ba64722f58e51'
    g=read(old/'gold.json');classes=g['classes']
    web=defaultdict(list);seen=set();docs=set();bank=[]
    for i,r in enumerate(g['rows']):
        seen.add(r['text'].lower())
        if r['split']!='train':continue
        docs.add(r['doc'])
        for u,v,s,l,y in r['hits']:
            if u==v:web[r['ids'][v],y[0]].append((i,v,classes.index(y),r['doc']))
    for k,items in sorted(web.items()):
        choices=[[a[:3],b[:3]]for a,b in itertools.combinations(items,2)if a[2]!=b[2]and a[3]!=b[3]]
        if choices:bank.append(choices)
    assert not docs&set(r['doc']for r in g['rows'][2436:])
    rows=[];inputs=[];train=[];groups=Counter()
    def one(t):
        ids=tok.encode_ordinary(' '+t)
        assert len(ids)==1,t
        return ids[0]
    def add(group,s,word,goals,tag):
        ids=tok.encode_ordinary(s)
        target=s
        idx=[j for j,k in enumerate(ids)if k==one(word)]
        assert len(idx)==len(goals),(s,idx)
        goal=ids.copy()
        for j,t in zip(idx,goals):
            goal[j]=one(t);target=target.replace(' '+word+' ',' '+t+' ',1)
        assert tok.decode(goal)==target and tok.encode_ordinary(target)==goal
        assert s.lower()not in seen and len(ids)<=384,s
        seen.add(s.lower());inputs.append(ids);groups[group]+=1
        rows.append([group,s,target,word,idx,goals,tag])
        if group=='train':train.append([idx[0],goal[idx[0]]])
    filler=' '.join(['On the way back, the visitors discussed a photograph that had been hanging above the fireplace for several years. They passed a row of shops and stopped briefly at a small bridge.','While the afternoon sun lit the empty square, a bell rang twice. Nobody in the library seemed to hear it. The librarian was shelving a stack of old books near a window.','At the end of the corridor a young woman left a coat and a notebook beside a blue chair. The rain had stopped, but the pavement was still wet.','A cyclist went past the museum and waved to a friend across the street. They had arranged to meet later in the evening after the streets were quiet again.']*2)
    for group in ['train','surface','cue','both','joint','long']:
        for k,line in enumerate(spec.splitlines()):
            word,y,z,left,right=line.split('|')
            for j in range(8 if group=='train'else 4):
                idx=j+(8 if group in ['cue','both','joint','long']else 0)
                clauses=[word+' '+x.split(';')[idx]for x in (left,right)]
                if group in ('joint','long'):
                    for rev in (0,1):
                        a,b=clauses[::1-2*rev]
                        text='Mira may '+a+'. '+(filler+' 'if group=='long'else '')+'Jon will not '+b+'.'
                        add(group,text,word,[y,z][::1-2*rev],[j,rev])
                        if rev:assert sorted(inputs[-1])==sorted(inputs[-2])
                else:
                    for m in (range(4)if group=='train'else [0]):
                        head=novel[j]if group in ['surface','both']else prefix[(j+m*2+k)%8]if group=='train'else prefix[(j+k+1)%8]
                        for a,t in zip(clauses,(y,z)):
                            add(group,head+' '+a+('?'if head.startswith(('Would','Do '))else '.'),word,[t],[j,m])
        w.check()
    count=len(train)
    assert count==640 and len(inputs)==1040
    assert all(train[i][0]==train[i+1][0]and train[i][1]!=train[i+1][1]and inputs[i][train[i][0]]==inputs[i+1][train[i][0]]for i in range(0,count,2))
    print(len(bank),sum(map(len,bank)),groups,len(inputs),sum(map(len,inputs)),max(map(len,inputs)),max(map(len,inputs[:count])))
    return dict(inputs=inputs,training=dict(train=train,bank=bank),gold=rows)
if __name__=='__main__':
    assert __debug__ and shutil.disk_usage(P).free>110*2**30
    obj=make()
    out=P/'research/artifacts/ed_v828_dec16'
    out.mkdir(exist_ok=False)
    for k,x in obj.items():
        f=out/(k+'.json')
        with f.open('x')as fp:json.dump(x,fp)
        print(k,sha(f))
