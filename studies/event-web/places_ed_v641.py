"""Authored same-vocabulary scope pairs. Restrict the reading tests to overt dependencies."""
def make():
    rows=[]
    names='Verlon Darsin Malver Yendrin Olnar Savden Orlian Jirwen Nallor Keffrin Ralvyn Terwan Pildor Samven Berlen Tavren Welvor Dilren Nelfin Orven Zalbin Ferlin Kerwel Rivor Lomsen Dalwen Kervyn Elwinor Rednor Velmir Tynlen Brelor Galvinor Karvim Edlenor Julrin Wesrin Hinora Nolven Velwen'.split()
    for i in range(20):
        a,b=names[2*i:2*i+2]
        v,t=[('push','pushed'),('ignore','ignored'),('block','blocked'),('avoid','avoided'),('follow','followed')][i%5]
        for kind,x in [('not_first',f'{a} did not deliberately {v} {b}.'),('intent_first',f'{a} deliberately did not {v} {b}.'),
                       ('outer',f'{a} did not say that {b} opened the box.'),('inner',f'{a} said that {b} did not open the box.'),
                       ('active',f'{a} {t} {b} yesterday.'),('passive',f'{b} was {t} by {a} yesterday.')]:
            rows.append(dict(id=i,person=a.lower(),other=b.lower(),verb=v,past=t,kind=kind,x=x))
    return rows
