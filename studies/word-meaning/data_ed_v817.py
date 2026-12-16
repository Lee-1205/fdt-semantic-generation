"""Word meaning. Offline annotation alignment only. UD English EWT r2.17 / STREUSLE CC BY-SA 4.0."""
from pathlib import Path
import sys,json,re,hashlib,collections,time,shutil
from data_ed_v779 import tokenizer
from ed_memory_v576 import Watch
P=Path(__file__).resolve().parents[1]
root=P/'research/artifacts/ed_ewt_r217_dec15'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def build():
    watch=Watch();watch.check(True);t0=time.monotonic()
    bpe=tokenizer()
    rows=[];seen=set();docs=set();stats=collections.Counter()
    for split,pin in [('train','6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c'),('dev','de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12')]:
        f=root/('en_ewt-ud-'+split+'.conllu')
        assert sha(f)==pin
        for b in f.read_text(encoding='utf8').split('\n\n'):
            if 'Supersense=' not in b:continue
            watch.check()
            assert time.monotonic()-t0<90
            sid=re.search('^# sent_id = (.+)$',b,re.M)[1]
            doc=sid.rsplit('-',1)[0]
            assert sid.startswith('reviews-')
            if split=='train':docs.add(doc)
            else:assert doc not in docs
            text=re.search('^# text = (.+)$',b,re.M)[1]
            ids=bpe.encode_ordinary(text)
            if len(ids)>128 or text.lower().strip() in seen:stats[split+'_long_or_repeat']+=1;continue
            seen.add(text.lower().strip())
            toks=[bpe.decode_single_token_bytes(i)for i in ids]
            assert b''.join(toks)==text.encode()
            lines=[l.split('\t')for l in b.splitlines()if not l.startswith('#')and l]
            ranges={};skip=set();banned=set()
            cur=0
            for l in lines:
                if '.' in l[0]:continue
                if '-' in l[0]:
                    a,c=map(int,l[0].split('-'));skip.update(range(a,c+1))
                else:
                    i=int(l[0])
                    for n in re.findall(r'MWELen(?:\[weak\])?=(\d+)',l[-1]):banned.update(range(i,i+int(n)))
                    if i in skip:continue
                while cur<len(text)and text[cur].isspace():cur+=1
                if not text.startswith(l[1],cur):break
                if '-'not in l[0]:ranges[i]=(len(text[:cur].encode()),len(text[:cur+len(l[1])].encode()))
                cur+=len(l[1])
            else:
                if text[cur:].strip():stats[split+'_misalign']+=1;continue
                hits=[];starts={};ends={};x=0
                for j,t in enumerate(toks):
                    starts[x+len(t)-len(t.lstrip())]=j;x+=len(t);ends[x]=j
                for l in lines:
                    a=re.search(r'(?:^|\|)Supersense=([nv]\.[a-zA-Z]+)',l[-1])
                    if not(a and l[0].isdigit() and (l[3],a[1][0]) in [('NOUN','n'),('VERB','v')]):continue
                    i=int(l[0])
                    if i in skip|banned or 'MWE' in l[-1]:stats[split+'_mwe']+=1;continue
                    s,e=ranges[i]
                    if s not in starts or e not in ends or not l[1].isalpha():stats[split+'_unresolved']+=1;continue
                    u,v=starts[s],ends[e]
                    assert b''.join(toks[u:v+1]).lstrip()==l[1].encode()
                    hits.append([u,v,l[1],l[2].lower(),a[1]])
                if hits:rows.append(dict(split=split,sid=sid,doc=doc,ids=ids,hits=hits,text=text))
                continue
            stats[split+'_misalign']+=1
    print(stats)
    return rows

def panels(rows):
    tok=tokenizer()
    def add(panel,word,sent,y,j):
        a=sent.index(' '+word+' ')+1 if ' '+word+' ' in sent else sent.index(' '+word)+1
        assert sent.count(' '+word)==1
        ids=tok.encode_ordinary(sent)
        d=[tok.decode_single_token_bytes(i)for i in ids]
        u=next(i for i in range(len(d))if len(b''.join(d[:i]))+len(d[i])-len(d[i].lstrip())==a)
        v=next(i for i in range(len(d))if len(b''.join(d[:i+1]))==a+len(word))
        assert b''.join(d[u:v+1]).lstrip()==word.encode()
        assert sent.lower()not in {r['text'].lower()for r in rows}
        rows.append(dict(split=panel,sid=f'{panel}_{word}_{j}',doc=f'{panel}_{word}_{j}',ids=ids,text=sent,hits=[[u,v,word,word,y]]))
    for line in """time|n.EVENT|n.TIME|This is the third time my card has failed.|That was the only time we argued.|We had plenty of time before departure.|The clock showed the correct time again.
took|v.stative|v.motion|The renovation took nearly a month.|The crossing took exactly four hours.|Her aunt took the twins to Denver.|The driver took us across the border.
take|v.stative|v.motion|The tests will take an hour.|How long will the repairs take today?|Please take the puppy to the vet.|Could you take my brother home?
meal|n.FOOD|n.EVENT|I reheated my meal in a skillet.|They wrapped the meal in foil.|A speech followed the meal that evening.|We discussed the budget during the meal together.
had|v.stative|v.consumption|The inn had a wide staircase.|The room had a narrow doorway.|I had toast and coffee for breakfast.|They had soup and bread for lunch.
see|v.perception|v.cognition|I can see the lighthouse through the window.|From the roof you can see the mountains.|Now I see why you resigned.|We finally see what the author meant.
order|n.COMMUNICATION|n.FOOD|The clerk entered my order into the system.|The cashier wrote down our order on paper.|I ate my entire order with chopsticks.|The cook fried my order in olive oil.
room|n.ARTIFACT|n.COGNITION|The carpenter renovated the room last week.|The contractor painted every room upstairs.|There is still room for improvement.|The estimate leaves little room for negotiation.
get|v.possession|v.change|Did you get a refund from the seller?|We will get our money back soon.|The nights get colder in October.|The leaves get darker every day.
made|v.creation|v.stative|She made a quilt from old shirts.|My father made fresh pasta by hand.|The curtains made the room look bigger.|The paint made the walls look brighter.
feel|v.cognition|v.emotion|I feel that the estimate is too high.|We feel that the deadline is unrealistic.|I feel anxious about tomorrow.|The children feel delighted about their trip.
place|n.GROUP|n.LOCATION|The place hired a new chef.|Our favorite place offers free delivery.|We marked the place on a map.|We found the place where the roads meet.""".splitlines():
        w,y,z,*s=line.split('|')
        for j,t in enumerate(s):add('fresh',w,t,y if j<2 else z,j)
    for line in """bank|We withdrew cash from the bank yesterday.|The bank refused our mortgage application.|The ducks rested beside the bank of the river.|A willow grew on the muddy bank near the stream.
bat|A small bat flew from the cave.|The bat slept upside down in the attic.|He swung the bat at the ball.|The player broke his wooden bat during practice.
crane|The crane caught a fish in the pond.|A white crane spread its wings.|The crane lifted the steel beam.|A worker operated the crane at the building site.
seal|The seal dived beneath the ice.|The aquarium fed a young seal some fish.|The seal on the jar kept air out.|Check the rubber seal for leaks.
spring|The flowers bloom in spring each year.|After winter the first days of spring felt warm.|A steel spring snapped inside the clock.|The mattress has a broken spring under the cover.
mouse|The mouse escaped from the cat.|A gray mouse ate some cheese.|I clicked the mouse twice.|She plugged her mouse into the computer.
pitch|The violinist adjusted the pitch of one string.|The singer could hear the pitch of the note.|The players ran across the pitch before kickoff.|A referee inspected the muddy pitch after the match.
date|We marked the date on our calendar.|The letter bore no date at the top.|She removed the pit from a date before eating it.|A dried date tastes very sweet.
bark|The dog gave a sharp bark outside.|One loud bark woke the neighbors.|Beetles hid under the bark of a tree.|We peeled a strip of bark from the trunk.
rock|The climber stood on a rock above the valley.|A heavy rock blocked the trail.|The band plays rock at local clubs.|He prefers rock to jazz.
club|She joined a club for young writers.|The club elected its new president.|The guard carried a heavy wooden club.|He struck the door with a club in his hand.
light|The light from the sun faded.|I could barely read in the dim light.|Turn left at the traffic light near the school.|The driver stopped at a red light before the bridge.
match|The football match ended in a draw.|Fans cheered after the final match of the season.|She struck a match to start the fire.|We lit the candle with a single match from the box.
coach|The coach trained the players after school.|Their coach chose the starting team.|A coach took visitors to the airport.|The passengers boarded the coach for London.
file|I saved the file on my laptop.|The folder contained a large image file from work.|The carpenter used a file to smooth the edge.|A metal file has sharp ridges for shaping steel.
fan|A loyal fan asked for an autograph.|She has been a fan of that band for years.|The ceiling fan moved warm air around.|He switched on the fan to cool the room.
palm|He held the coin in his palm for a minute.|A cut across her palm made writing painful.|A tall palm grew beside the beach.|Coconuts fell from a palm near the hotel.
ring|The bride wore a silver ring on her finger.|She sold a diamond ring to the jeweler.|The sudden ring of the telephone startled us.|I heard a faint ring from the doorbell.
watch|He checked his watch to see the time.|She wears a gold watch on her wrist.|The sailor took the night watch at sea.|The guards kept watch until dawn.
port|The cargo ship arrived in port at dawn.|A fishing boat left the busy port before sunrise.|The cable fits into the port on your laptop.|Connect the keyboard to a spare port on the computer.
bill|The waiter brought our bill after dessert.|We paid the electricity bill online.|The senate passed a bill on education.|Lawmakers debated the new bill for hours.
yard|The children played in the yard behind our house.|We planted flowers in the front yard last summer.|A yard contains three feet.|The tailor measured a yard of cloth.
capital|The capital of France attracts many tourists.|The embassy moved to the capital of the country.|Investors provided capital for a new business.|The firm needs more capital to expand.
cell|The prisoner spent years in a cell alone.|The guard locked the cell after dinner.|The scientist studied a cell under the microscope.|Each living cell contains genetic material.
letter|She mailed a letter to her uncle.|The envelope held a long letter from home.|The first letter of the alphabet is A.|He spelled the word with one letter missing.
board|The carpenter cut a board with a saw.|He nailed a wooden board across the window.|The board appointed a new director.|Members of the board voted on the budget.
organ|The heart is an organ that pumps blood.|A donor provided an organ for transplant.|The musician played the organ at church.|The old organ has hundreds of pipes.
plant|I watered the plant on the windowsill.|The garden plant grew new leaves.|The steel plant employs a thousand workers.|A machine broke down at the manufacturing plant yesterday.
jam|We spread strawberry jam on toast.|She made a jar of jam from fresh berries.|The traffic jam delayed our bus.|Cars sat in a long jam on the highway.
bass|The fisherman caught a bass in the lake.|A large bass swam under the boat.|She played bass in a jazz band.|The musician tuned his bass before the concert.
key|He unlocked the front door with a key from his pocket.|The spare key fits this rusty lock.|The orchestra played in the key of C.|We sang the song in a lower key this time.
court|The judge entered the court before the trial.|The lawyer argued the case in court yesterday.|The tennis court was wet after the rain.|The players dribbled down the basketball court together.""".splitlines():
        w,*s=line.split('|')
        for j,t in enumerate(s):add('old',w,t,str(j//2),j)
    return rows

def persist(rows):
    data=[];train=[];test=[];isolated={};vocab=set()
    for i,r in enumerate(rows):
        data.append(r['ids'])
        for u,v,w,l,s in r['hits']:
            key=tuple(r['ids'][u:v+1])
            if r['split']=='train':
                train.append([i,v,s]);vocab.add(s)
            else:
                j=isolated.setdefault(key,len(isolated)+len(rows))
                test.append([i,v,j,len(key)-1])
    assert len(train)==9204 and len(vocab)==40 and len(rows)==3048
    data.extend(list(k)for k in isolated)
    assert len(data)<4500
    labels=sorted(vocab)
    groups=collections.Counter()
    for r in rows:groups[r['split']]+=len(r['hits'])
    assert len(test)==1294 and len({tuple(x)for x in data[:2436]}&{tuple(x)for x in data[2436:3048]})==0
    print(len(data),sum(map(len,data)),max(map(len,data)),groups)
    return dict(inputs=data,train=[[i,j,labels.index(s)]for i,j,s in train],select=test,gold=dict(classes=labels,rows=rows))
if __name__=='__main__':
    assert __debug__ and shutil.disk_usage(P).free>110*2**30
    bundle=persist(panels(build()))
    out=P/'research/artifacts/ed_v817_dec16'
    out.mkdir(exist_ok=False)
    for k,obj in bundle.items():
        f=out/(k+'.json')
        with f.open('x') as h:json.dump(obj,h)
        print(k,sha(f))
