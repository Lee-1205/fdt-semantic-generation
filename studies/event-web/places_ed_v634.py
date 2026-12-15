"""Matched PP scope and before/after transfer. Evaluation references only."""
def make():
    people='Adril Borvek Cirdal Drovin Elsin Farvek Gorven Hadril Irsen Jarvil Kerlan Lunver Mardos Norvin Olber Pavrin Quenla Rosvin Sorvik Tilver Ulmir Vedra Wilven Xandir Yelric Zodrin Amrol Betlin Cyrson Delnor Eklis Fovran Golra Horvis Ildren Jovris Kelvinor Lerdis Mervak Nolvi'.split()
    sites='museum library hospital bakery studio'.split()
    roles='painter guard doctor baker artist'.split()
    tasks='painted waited worked rested stayed'.split()
    verbs='left delivered packed opened closed'.split()
    things='boxes parcels bags letters jars'.split()
    rows=[]
    for i in range(20):
        j=i%5;person,other=people[2*i:2*i+2]
        site,role,work=sites[j],roles[j],tasks[j]
        u=(i//5+2*j)%5;verb,item=verbs[u],things[u]
        place=['near the river','beside the station','across the street','at the entrance to the park'][i//5]
        body=f'{person} reported that the local {role} who {work} in the old {site}'
        tail=f'had not {verb} three {item}'
        # before-subject and after-predicate variants place the PP in separate finite clauses
        for kind,x in [
          ('early',f'{body} {place} {tail} yesterday.'),
          ('late',f'{body} {tail} {place} yesterday.'),
          ('forced_early',f'{body} {place} {tail} at home yesterday.'),
          ('no_place',f'{body} {tail} yesterday.'),
          ('simple_early',f'{other} said that the {role} who {work} in the {site} {place} had {verb} the {item}.'),
          ('simple_late',f'{other} said that the {role} who {work} in the {site} had {verb} the {item} {place}.')]:
            rows.append(dict(x=x,kind=kind,id=i,person=(other if kind.startswith('simple')else person).lower(),site=site,role=role,work=work,verb=verb,item=item,place=place,head=['river','station','street','entrance'][i//5]))
    return rows
