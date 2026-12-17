"""Controlled reported events. Surface generator and scoring fields are strictly offline."""
import numpy as np
from random import Random
NAMES='tom peter david mary john sam kim steve jane bob alice ben michael frank linda helen bill ann jim james mike dan susan jack george lucy rose richard betty joe sally henry paul emma matt sue kate amy mark carol harry tim andy jenny julia robert daniel brian'.split()
NOVEL='annie max alan pat lisa eric nancy alex julie charles elizabeth maria rosa anna steven meg clark nick ken rick sarah ron jimmy carl scott luke jill larry eva oscar patrick ted andrew'.split()
DAYS='monday tuesday wednesday thursday friday saturday sunday'.split()
NUM='two three four five six seven eight nine ten'.split()
# first 2 / first 16 / final 8, equal exposure to the surrounding grammar
CUES=[s.split('|') for s in [
'during the tennis match|at match point|in the opening set|during the doubles final|for the volleyball team|into the net|with heavy spin|on the grass court|during tennis practice|at the start of the game|against a left handed opponent|in the second set|at the tennis club|during the tournament|in the final set|on a clay court|to win the point|after winning the coin toss|across the net|in the doubles match|to start the rally|in the volleyball final|on the indoor court|against the tennis champion',
'time in prison|a jail sentence|three years for robbery|time behind bars|a sentence for theft|ten years for murder|time in the county jail|a sentence for fraud|two years in prison|time for assault|a term in jail|time for stealing|a sentence for bank robbery|five years behind bars|a prison term|time in a federal prison|a term for theft|six months in custody|a sentence for drug crimes|time before parole|a year in the county jail|a sentence for armed robbery|time after the conviction|a term behind bars',
'lunch at school|coffee to the guests|hot soup|dinner at the hotel|breakfast at home|tea at the cafe|bread to hungry children|rice to the workers|cake at the party|sandwiches at the bar|steak to the customers|drinks at the wedding|fish at the restaurant|meals at the school|coffee after lunch|soup at the hotel|tea to the visitors|breakfast to the patients|dinner at the wedding|a hot meal|the birthday cake|meals to the families|sandwiches at the reception|rice and fish',
'in the army|in the navy|as a soldier|in the air force|in the armed forces|as a military pilot|during the war|in a combat unit|as an army officer|in the military|with the marines|as a sailor|as a pilot in the navy|in the national guard|with the troops overseas|in uniform|in the infantry|on active duty|as a combat pilot|as a captain in the army|with the fleet|as a military nurse|in the border war|as an officer abroad']]
TOPICS=['sports','prison','food','military service']
def compose(v,mode,ci):
    day,a,b,t,c,k,n=v
    intro=[f'on {day} {a} told {b} {t} times that',
           f'{a} told {b} {t} times on {day} that',
           f'on {day} {b} was told {t} times by {a} that',
           f'{b} was told by {a} {t} times on {day} that',
           f'{t} times on {day} {a} told {b} that',
           f'{t} times on {day} {b} was told by {a} that',
           f'on {day} {b} heard from {a} {t} times that',
           f'{a} told {b} on {day} {t} times that'][mode]
    src=intro+' '+c+(' did not serve 'if n else ' served ')+CUES[k][ci]
    tgt=f'on {day} {a} told {b} {t} times that {c} '+('did not serve'if n else 'served')+' . the topic was '+TOPICS[k]+' .'
    marks=[src.split().index(x)for x in v[:5]]
    return dict(x=src,y=tgt,facts=list(v),mode=mode,cue=ci,marks=marks)
def make():
    assert all(len(x)==len(set(x))==24 for x in CUES)
    assert not set(NAMES)&set(NOVEL)
    rng=Random(1017)
    def facts(pool,k,n):
        a,b,c=rng.sample(pool,3)
        return (rng.choice(DAYS),a,b,rng.choice(NUM),c,k,n)
    tr=[[],[]]
    used=set()
    for j in range(8192):
        k=j%4;n=j//4%2;mode=j//8%4;ci=j//32%16
        v=facts(NAMES,k,n)
        while v in used:v=facts(NAMES,k,n)
        used.add(v)
        for modei,t in enumerate(tr):t.append(compose(v,mode,ci%2 if modei==0 else ci))
    val={k:[]for k in ['seen','names','clues','syntax','both','swap','neg','count','day','passive','sense']}
    for j in range(512):
        k=j%4;n=j//4%2;mode=j//8%4;ci=j//32%16
        v=facts(NAMES,k,n)
        while v in used:v=facts(NAMES,k,n)
        used.add(v)
        val['seen'].append(compose(v,mode,ci))
        v=facts(NOVEL,k,n)
        while v in used:v=facts(NOVEL,k,n)
        used.add(v)
        day,a,b,t,c,_,_=v
        val['names'].append(compose(v,mode,ci))
        val['syntax'].append(compose(v,mode+4,ci))
        val['both'].append(compose(v,mode+4,16+ci%8))
        def put(key,u,m=mode):val[key].append(compose(u,m,16+ci%8))
        put('clues',v)
        put('swap',(day,b,a,t,c,k,n))
        put('passive',v,mode^2)
        put('neg',(*v[:-1],1-n))
        put('count',(day,a,b,NUM[(NUM.index(t)+1)%9],c,k,n))
        put('day',(DAYS[(DAYS.index(day)+1)%7],*v[1:]))
        put('sense',(*v[:5],(k+1)%4,n))
    for t in tr:
        assert len(set(z['x']for z in t))==len(t)
        assert len(set(z['y']for z in t))==len(t)
        for key in 'xy':
            assert not {z[key]for z in t}&{z[key]for w in val.values()for z in w}
    return tr,val
