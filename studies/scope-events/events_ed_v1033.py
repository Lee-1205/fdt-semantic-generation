"""Offline training and disjoint event panels. Surface generator and scoring fields are strictly offline."""
import numpy as np
from random import Random
NAMES='tom peter david mary john sam kim steve jane bob alice ben michael frank linda helen bill ann jim james mike dan susan jack george lucy rose richard betty joe sally henry paul emma matt sue kate amy mark carol harry tim andy jenny julia robert daniel brian'.split()
NOVEL='annie max alan pat lisa eric nancy alex julie charles elizabeth maria rosa anna steven meg clark nick ken rick sarah ron jimmy carl scott luke jill larry eva oscar patrick ted andrew'.split()
DAYS='monday tuesday wednesday thursday friday saturday sunday'.split()
NUM='two three four five six seven eight nine ten'.split()

import re
THINGS='books cards flowers hats boxes clocks shoes apples maps cars tickets coins letters bags pens cakes cups bottles jars dolls roses rings pencils glasses newspapers photos pictures stamps sandwiches coats toys files chairs keys notes socks balls towels plates eggs notebooks shirts tools games packages bikes watches cameras'.split()
OTHER='oranges cherries bananas posters paintings tables candles computers drums papers potatoes vegetables knives signs jackets bicycles rifles baskets envelopes batteries scissors gloves slippers umbrellas'.split()
ACTIONS=[('give','gave','given'),('sell','sold','sold'),('send','sent','sent'),('lend','lent','lent'),('show','showed','shown'),('hand','handed','handed')]
# codes are for constructing labelled material only.
POS=['PAST','did BASE','really PAST','did actually BASE','managed to BASE','did not fail to BASE','was able to BASE','actually PAST']
NEG=['did not BASE','never PAST','failed to BASE','did not manage to BASE','was unable to BASE','almost PAST','did fail to BASE','did not actually BASE']
P2=['did indeed BASE','had not failed to BASE','never failed to BASE','did not actually fail to BASE']
N2=['never managed to BASE','had failed to BASE','was really unable to BASE','nearly PAST']
def words(x):return re.findall(r"[A-Za-z]+|[^\sA-Za-z]",x)
def realize(f,m,t,ext=False):
    d,a,b,n,o,j,neg=f
    base,past,part=ACTIONS[j]
    form=((N2 if neg else P2)if ext else(NEG if neg else POS))[t]
    vp=form.replace('PAST',past).replace('BASE',base)
    voice='was not ' if neg else 'was '
    pv='were not ' if neg else 'were '
    # Dates in these examples qualify the event being reported.
    text=[f'on {d}, {a} {vp} {b} {n} {o}',f'{a} {vp} {n} {o} to {b} on {d}',
          f'{a} {vp} {b} {n} {o} on {d}',f'on {d}, {n} {o} {pv}{part} to {b} by {a}',
          f'{b} {voice}{part} {n} {o} by {a} on {d}',f'on {d}, {a} {vp} {n} {o} to {b}',
          f'on {d}, {b} {voice}{part} {n} {o} by {a}',f'{n} {o} {pv}{part} to {b} by {a} on {d}',
          f'{a} on {d} {vp} {b} {n} {o}',f'{b} {voice}{part} {n} {o} on {d} by {a}'][m]
    return text
def canonical(f):
    d,a,b,n,o,j,neg=f
    pred='did not '+ACTIONS[j][0] if neg else ACTIONS[j][1]
    return f'On {d}, {a} {pred} {b} {n} {o}.'
def join(parts,links):
    src='';positions=[];breaks=[]
    for i,frag in enumerate(parts):
        if i:
            gap=links[i-1];left=gap.rstrip().endswith('.')
            breaks.append(len(words(src)))
            src+=gap
        if i==0 or left:frag=frag[:1].upper()+frag[1:]
        positions.append(len(words(src)))
        src+=frag
    return src+'.',positions,breaks
def form(fs,modes,ts,links,ext=False):
    chunks=[realize(f,m,t,ext)for f,m,t in zip(fs,modes,ts)]
    x,st,br=join(chunks,links)
    a=words(x);marks=[];verbs=[]
    for f,seg,u in zip(fs,chunks,st):
        w=words(seg.lower())
        marks.append([u+w.index(i.lower())for i in f[:5]])
        verbs.append(u+next(i for i,v in enumerate(w)if v in ACTIONS[f[5]]))
    return dict(x=x,y=list(map(canonical,fs)),f=fs,m=modes,mark=marks,verb=verbs,cut=br)
LINKS=[' and ', ', but ', '. ', ', while ', '; ']
def facts(r,novel,count):
    names=NOVEL if novel else NAMES
    objects=OTHER if novel else THINGS
    def draw(l,n):
        return [w for j in range((n+len(l)-1)//len(l)) for w in r.sample(l,len(l))][:n]
    nm=draw(names,count*2);ds=draw(DAYS,count);ns=draw(NUM,count);obj=draw(objects,count)
    return [[ds[i].title(),nm[i*2].title(),nm[i*2+1].title(),ns[i],obj[i],r.randrange(6),r.randrange(2)] for i in range(count)]
def train():
    r=Random(1033)
    for i in range(8192):
        fs=facts(r,False,2)
        yield form(fs,[r.randrange(6)for _ in fs],[r.randrange(8)for _ in fs],[r.choice(LINKS)])
def panels():
    from collections import Counter
    r=Random(92337)
    tests={k:[]for k in ['seen','base','reverse','scope','number','day','thing','predicate','voice','syntax','combine','shared']}
    for i in range(256):
        fs=facts(r,True,2)
        fs[0][-1]=i%2;fs[1][-1]=1-i%2;fs[1][5]=fs[0][5]
        m=[i//2%3,i//6%3];g=[LINKS[i//18%len(LINKS)]];t=[0,0]
        def put(k,rows=fs,mode=m,v=t,gap=g,ext=False):
            entry=form(rows,mode,v,gap,ext)
            tests[k].append(entry)
        put('seen',facts(r,False,2))
        put('base')
        for key,u,v in [('reverse',1,2),('number',3,None),('day',0,None),('thing',4,None),('predicate',5,None),('scope',6,None)]:
            q=[f[:]for f in fs]
            if key=='reverse':q[0][u],q[0][v]=q[0][v],q[0][u]
            elif key=='predicate':q[0][u]=(q[0][u]+1)%6
            else:q[0][u],q[1][u]=q[1][u],q[0][u]
            if key in ('number','day','thing','scope','reverse'):
                assert Counter(words(tests['base'][-1]['x'].lower()))==Counter(words(form(q,m,t,g)['x'].lower()))
            put(key,q)
        put('voice',mode=[3+i%2,4-i%2])
        put('syntax',mode=[6+i%4,6+(i+2)%4],gap=[', whereas '])
        put('combine',v=[i//2%4,i//8%4],ext=True)
        q=[f[:]for f in fs]
        q[1][1],q[1][2],q[1][4]=q[0][2],q[0][1],q[0][4]
        put('shared',q)
    return tests
