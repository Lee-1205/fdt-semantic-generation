"""Independent author controls. Evaluator only."""
def auxiliary():
    out=[]
    for i,name in enumerate(('Sally','Jane','Tom','Harry','Claire','Max','Susan','Mike')):
        n=3210+163*i
        for kind,s in [
            ('money', f'{name} paid ${n:,} today.'),
            ('raw', f'{name} paid ${n} today.'),
            ('later', f'{name} called back ${n:,} later.'),
            ('price', f'{name} sold the car for ${n:,}.25 last year.'),
            ('pound', f'{name} spent £{n:,} on the car.'),
            ('euro', f'{name} paid €{n:,} for the car.'),
            ('two', f'{name} paid ${n:,} and ${n+1:,}.'),
            ('neg', f'{name} lost -${n:,} yesterday.'),
            ('identifier', f'The code was {n}.'),
            ('pin', f'The PIN is 0{n}.'),
            ('telephone', f'Please call 555-{n} today.'),
            ('date', f'{name} left on 10/{10+i}/2024.')]:
            out.append(dict(block=i,kind=kind,x=s))
    return out
