"""Held local diagnostic. All controls written before training, English, no extra TRAIN."""
def build(known):
    names='Belrin Tavora Delvi Corven Marlet Jesrin Nivor Kevira Terwyn Halven Solvi Levik Orwin Velra Vellin Omari Davor Calri Merwin Tivon Garlan Noven Sovin Jeslin'.split()
    objects=[x for x in 'beakers oars flutes mittens lanterns spoons spools lockets kettles scarves ladles goblets cymbals awls brooches mallets clasps'.split() if x not in known][:12]
    assert len(objects)==12 and all(x.lower() not in known for x in names)
    cases=[]
    for j,w in enumerate(objects):
        a,b=names[2*j:2*j+2]
        q,r=(('four','two'),('three','five'),('six','three'))[j%3]
        def add(kind,x,l,m,count,when,neg=False):
            cases.append(dict(block=j,kind=kind,x=x,actor=l.lower(),other=m.lower(),item=w,count=count,time=when,neg=neg))
        add('simple',f'{a} sent {q} {w} to {b} yesterday.',a,b,q,'yesterday')
        add('reverse',f'{b} sent {q} {w} to {a} yesterday.',b,a,q,'yesterday')
        add('negative',f'{a} did not send {q} {w} to {b} yesterday.',a,b,q,'yesterday',True)
        add('quantity',f'{a} sent {r} {w} to {b} yesterday.',a,b,r,'yesterday')
        add('time',f'{a} sent {q} {w} to {b} today.',a,b,q,'today')
        add('dative',f'{a} sent {b} {q} {w} yesterday.',a,b,q,'yesterday')
        add('content',f'{a} said that {b} had ordered {q} {w} yesterday.',a,b,q,'yesterday')
        add('relative',f'{a} thanked the nurse whom {b} had visited yesterday.',a,b,None,'yesterday')
        add('long',f'{a} said that the young nurse who worked in the small clinic at the end of the street had not sent {q} {w} to {b} yesterday.',a,b,q,'yesterday',True)
        add('boundary',f'{a} sent {q} {w} to {b} yesterday. {b} did not send {r} {w} to {a} today.',a,b,q,'yesterday')
        cases[-1]['second_count']=r
    assert len(cases)==len(set(c['x']for c in cases))==120
    return cases
