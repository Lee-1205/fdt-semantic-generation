"""V604 offline training labels, evaluation labels and predeclared transfer checks."""
from data_ed_v602 import label,corpus,root,units,split,norm
from graph_ed_v604 import TYPES
from collections import Counter

def align(x,words):
    tokens=units(split(x))
    at=[i for i,u in enumerate(tokens,1)for c in u]
    loc={'0':0};n=0
    for r in words:
        n+=len(norm(r[1]))
        loc[r[0]]=at[n-1]
    assert n==len(at)
    counts=Counter(loc.values())
    arcs=[[-1,-1]for _ in tokens]
    for r in words:
        dep=loc[r[0]];head=loc[r[6]]
        if counts[dep]>1 or counts[head]>1 or dep==head:continue
        rel='neg' if r[2].lower()=='not' and r[7]=='advmod' else r[7]
        if rel not in TYPES:rel=rel.split(':')[0]
        arcs[dep-1]=[head,TYPES.index(rel) if rel in TYPES else TYPES.index('dep')]
    return arcs

def checks():
    # 16 matched blocks, five verb frames and two controls for digits and unseen spelling.
    people="Mary Peter James Paul Anna Tom Jack Frank Sarah Lucy Michael Carol Sam Jacob David Emma".split()
    things="books tickets flowers cards packages letters tables chairs cameras shoes bags photos boxes notes bottles gifts".split()
    new="Kalveth Mepra Norith Bavrel Telkin Yasminne Uldor Savrix Girwen Dovale Xelban Zorlin Avenna Kafric Lurney Perdin".split()
    result=[]
    for i,a in enumerate(people):
        b=people[(i+5)%16];c=people[(i+9)%16]
        o=things[i];u=things[(i+6)%16];v=things[(i+10)%16]
        for key,x in [
            ('basic',f'{a} sent two {o} to {b} yesterday.'),
            ('reverse',f'{b} sent two {o} to {a} yesterday.'),
            ('embedded',f'{a} said that {b} bought two {o} yesterday.'),
            ('outer_not',f'{a} did not say that {b} bought two {o} yesterday.'),
            ('inner_not',f'{a} said that {b} did not buy two {o} yesterday.'),
            ('number',f'{a} said that {b} bought five {o} yesterday.'),
            ('time',f'{a} said that {b} bought two {o} today.'),
            ('digits',f'{a} said that {b} bought 25 {o} yesterday.'),
            ('novel',f'{new[i]} sent two {o} to {new[(i+5)%16]} yesterday.'),
            ('novel_item',f'{a} sent two {new[i].lower()}s to {b} yesterday.'),
            ('long',f'{a} said that {b} bought two {o} on Monday and {c} reported that {a} sold three {u} on Tuesday but {b} did not buy five {v} on Friday.'),
            ('two',f'{a} bought two {o} on Monday. {b} sold three {u} on Tuesday.')]:
            result.append(dict(block=i,kind=key,x=x))
    return result
def build(w):
    train=[];docs=[];score=[];vocab=set();seen=set()
    for k in ('train','dev'):
        for i,(x,words,v,p)in enumerate(corpus(k)):
            if not i%256:w.check()
            row=label(x,words,v,p)
            row['arcs']=align(x,words)
            if k=='train':
                seen.add(norm(x));vocab.update(units(split(x)))
                train.append(dict(x=x,**{n:row[n]for n in ('y','arcs','tag','bits')}))
            else:
                row.update(seen=norm(x)in seen,unknown=[t for t in units(split(x))if t not in vocab])
                score.append(row);docs.append(x)
    extra=checks()
    assert len(set(norm(r['x'])for r in extra))==192
    assert all(norm(r['x'])not in seen and norm(r['x'])not in set(map(norm,docs))for r in extra)
    for r in extra:
        if r['kind']in ('novel','novel_item'):
            assert any(norm(t)not in vocab for t in split(r['x'])if t.isalpha())
    return train,docs,score,extra
