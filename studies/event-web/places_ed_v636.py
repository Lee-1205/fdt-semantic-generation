"""Independent application of the frozen post-readout rule. No lexical change to the module."""
def make():
    rows=[]
    for i,person in enumerate('Jadwin Melkorin Talvin Brenora Danvik Yeldra Filnor Ravien Solmir Edrana Uldrin Felvon Sarlen Hendril Wylva Fendrin Ivoril Lomira Nerlan Dalnor'.split()):
        role=['sailor','clerk','pilot','builder','singer'][i%5]
        work=['trained','studied','slept','lived'][i//5]
        site=['harbor','office','village','city','town'][i//5]
        verb=['carried','weighed','moved','bought','sold'][i%5]
        thing=['stones','bottles','mirrors','chairs','rings'][i%5]
        prep=['by','near','beside','behind'][i//5]
        loc=['bridge','canal','tower','mill','gate'][i%5]
        start=f'{person} explained that the {role} who {work} in the {site} had not {verb} five {thing}'
        for k,suffix in [('past',f'{prep} the {loc} yesterday'),('present',f'{prep} the {loc} today'),('bare','at work yesterday'),('double','at school today'),('since','since yesterday'),('until','until today')]:
            rows.append(dict(x=f'{start} {suffix}.',kind=k,id=i,person=person.lower(),role=role,work=work,site=site,verb=verb,item=thing,adp=suffix.split()[0],day=suffix.split()[-1],location=loc if k in ('past','present')else 'work' if k=='bare' else 'school' if k=='double'else None))
    return rows
