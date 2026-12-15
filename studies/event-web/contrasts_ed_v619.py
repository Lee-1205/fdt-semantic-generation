"""Held-out authored topics. Positives and gap negatives. Generators only for offline setup."""
def contrast():
    people='Luvetha Avrenil Dorevan Maralin Soventh Miralan Gorilda Kesvane Silenth Brivan Astella Valenor'.split()
    agents='Zelvine Pethrin Ronasen Belvor Widelle Someren Azvella Drewen Linwick Vesnara Taloran Kerindi'.split()
    others='Loredis Melvina Rovald Devrin Brenesa Selarin Konvare Feneth Wystara Astravi Plenor Silbeni'.split()
    objs='lampbelts pagecones stonebins rainpanels chalkclips reedrings deskpods keytins wheelstraps seedframes walltrays glassclips'.split()
    jobs='teacher writer captain farmer painter engineer lawyer waiter nurse clerk reporter banker'.split()
    plurals='teachers writers captains farmers painters engineers lawyers waiters nurses clerks reporters bankers'.split()
    rows=[]
    for i,(u,v,g,o,j,r)in enumerate(zip(people,agents,others,objs,jobs,plurals,strict=True)):
        verb=['bought','brought','sent'][i%3]
        part=f'that {v} had not {verb} four {o} yesterday'
        lead=f'{u} told '
        frame=lead+'the '+j+' '
        forms=dict(pronoun='her',proper=g,plural=r,definite='the '+j,article_plural='the '+r,determined='every '+j)
        for k,listener in forms.items():
            rows.append(dict(block=i,kind=k,x=lead+listener+' '+part+'.',speaker=u,agent=v,part=verb,item=o,recipient=listener.split()[-1]))
        for k,x in dict(
            positive=frame+part.replace('not ','')+'.',
            reversed=f'{v} told the {j} that {u} had not {verb} four {o} yesterday.',
            matrix_neg=f'{u} did not tell the {j} '+part.replace('not ','')+'.',
            left='When the storm ended, '+frame+part+'.',
            complex='When the storm ended, '+frame+part+' because the shop had closed before lunch.',
            joined=frame+part+'. '+f'{v} told {g} that {u} had {verb} four {o} today.',
            gap=frame+f'that {v} had interviewed the news.',
            gap_count=frame+f'that {v} had interviewed three lies yesterday.',
            gap_place=frame+f'that {v} had met at the station two jokes yesterday.',
            subject=frame+f'that had {verb} four {o} yesterday the news.',
            gap_content=frame+f'that {v} had met that the gate was closed.',
            questioned=f'Did {u} tell the {j} '+part+'?'
        ).items():
            rows.append(dict(block=i,kind=k,x=x,speaker=u,agent=v,part=verb,item=o,recipient=j))
    return rows
