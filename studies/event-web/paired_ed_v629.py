"""Independently authored contrasts. Training and transfer sets use disjoint vocabularies."""
from graph_ed_v604 import TYPES
from text_ed_v598 import split,norm
import random

def design(known,held):
    rng=random.Random(33629 if held else 11629)
    def names(n):
        items=[]
        while len(items)<n:
            w=''.join(rng.choice('bcdfghjklmnprstv')+rng.choice('aeiou') for _ in range(3))+rng.choice('nrls')
            if w not in known and w not in items:items.append(w)
        return [w.title()for w in items]
    people=names(32 if held else 196)
    if held:
        objects=[u for u in 'thimbles booklets canteens sashes compasses satchels skates saws pliers kilts mandolins amulets whistles sundials shears aprons necklaces yo-yos ladles tongs batons spoons'.split()if u not in known and u.isalpha()][:8]
        verbs=[('lent','lend'),('sold','sell')]
        dates=['today','yesterday']
    else:
        objects='parcels bookmarks marbles tumblers cups books bells coats tickets flowers baskets envelopes bowls coins maps chairs cards apples gloves boxes guitars tools pencils lamps brushes crates keys towels belts paintings'.split()
        verbs=[('gave','give'),('handed','hand'),('offered','offer'),('mailed','mail'),('brought','bring'),('passed','pass'),('showed','show')]
        dates=['yesterday','today']
    assert len(objects)>=8
    rows=[]
    for i in range(len(people)//2):
        a,b=people[2*i:2*i+2]
        w=objects[(i//2)%8] if held else objects[(i*13)%len(objects)]
        q=rng.choice('two three four five six seven eight nine'.split())
        v,stem=verbs[i%len(verbs)]
        def make(kind,day):
            # Independent offline TRAIN labels. No answer graph available to E at inference.
            text=[];arcs=[];tags=[]
            def add(u,h,rel,pos):
                text.append(u);arcs.append([h,TYPES.index(rel)]);tags.append([pos,0,0])
            if kind=='modifier':
                # Competing noun attachment: the speaker follows the road, no transfer.
                add(a,2,'nsubj',2);add('followed' if not held else 'took',0,'root',6)
                add('the',4,'det',9);add('road' if not held else 'route',2,'obj',1)
                add('to',6,'case',8);add('London' if not held else 'Berlin',4,'nmod',2)
                root=2
            elif kind=='relative':
                add(a,2,'nsubj',2);add('called' if not held else 'hired',0,'root',6)
                add('the',4,'det',9);add('teacher' if not held else 'driver',2,'obj',1)
                add('whom',8,'obj',5);add(b,8,'nsubj',2);add('had',8,'aux',7)
                add('met' if not held else 'helped',4,'acl:relcl',6);root=8
            else:
                neg=kind=='negative';dat=kind=='dative'
                root=4 if neg else 2
                add(a,root,'nsubj',2)
                if neg:add('did',root,'aux',7);add('not',root,'neg',11)
                add(stem if neg else v,0,'root',6)
                if dat:add(b,root,'iobj',2)
                add(q,root+2+int(dat),'nummod',10);add(w,root,'obj',1)
                if not dat:add('to',root+4,'case',8);add(b,root,'obl',2)
            add(day,root,'obl:unmarked',1);add('.',2 if kind in ('modifier','relative') else root,'punct',14)
            x=' '.join(text[:-1])+'.'
            assert split(x)==text and len(arcs)==len(tags)
            assert sum(h==0 for h,_ in arcs)==1
            for k in range(1,len(arcs)+1):
                j=k
                for _ in arcs:
                    if j==0:break
                    j=arcs[j-1][0]
                assert j==0
            rows.append(dict(x=x,arcs=arcs,tag=tags,block=i,kind=kind,day=day,verb=v))
        for k in (['to','dative','negative','relative','modifier']if held else ['to','dative','negative','relative' if i%2 else 'modifier']):
            for day in dates:make(k,day)
    assert len(rows)==len(set(r['x']for r in rows))==(160 if held else 784)
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['arcs']==b['arcs'] and a['tag']==b['tag'] and split(a['x'])[:-2]==split(b['x'])[:-2]
    return rows
