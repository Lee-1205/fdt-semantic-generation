"""Authored stress test. Same framework with new lexical combinations and held wording."""
def contrast():
    a='Marivon Yeleden Jorevis Vennika Elladen Nesarin Kirvelin Ferodin Palveri Crelisa'.split()
    b='Trevika Olintra Felven Honelith Wilenne Orlavan Valsevi Denivar Brovena Elidran'.split()
    things='glassprongs leafbinders mapstands reedboxes stonebricks roofhooks inkflutes wirepanels dotstamps painttrays'.split()
    people='singer author cook pilot reader dancer doctor sailor captain mechanic'.split()
    out=[]
    for j,(u,v,o,r)in enumerate(zip(a,b,things,people,strict=True)):
        w=['ordered','delivered','sold','found','packed'][j%5]
        t=f'{u} told the {r} that '
        clause=f'{v} had not {w} six {o} today'
        lead=f'{u} told the {r} that {v} had visited '
        d=dict(simple=t+clause+'.',
            question=f'Did {u} tell the {r} that {clause}?',
            alternative=f'Has {u} told the {r} that {clause}?',
            temporal='After the rain stopped, '+t+clause+'.',
            delay='While the station was open, '+t+clause+' because the truck had arrived late.',
            gap_seen=lead+'two stories today.',
            gap_new=lead+'two jokes today.',
            real=f'{u} told the {r} that {v} had written two stories today.',
            pronoun=f'{u} told her that {clause}.',
            negative=f'{u} did not tell the {r} that {v} had {w} six {o} today.',
            unlike=f'{u} told the {r} that {v} had not {w} the {o} today.',
            order=f'{v} told the {r} that {u} had not {w} six {o} today.')
        for k,x in d.items():
            out.append(dict(block=j,kind=k,x=x,speaker=u,agent=v,item=o,part=w,recipient=r))
    return out