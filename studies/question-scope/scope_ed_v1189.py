"""Read a typed event packet without source indices. Constrain grammatical
precedence only within an inverted clause. Surface clitics have their own bit."""
from noun_ed_v1176 import process
import numpy as np

def fix(z,previous,clitic,tag,scope=True):
    order=[];out=[];values=list(previous['values'])
    for j,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
        ids=list(previous['order'][j])
        if z['modes'][j,0] and scope:
            k=z['kind'][l:r];ng=z['neg'][l:r];ct=clitic[l:r]
            wh=[i for i in ids if k[i]==15 and tag[l+i]==47]
            aux=[i for i in ids if k[i]==13]
            neg=[i for i in ids if k[i]==15 and (ng[i]or ct[i])]
            if len(aux)==1 and len(neg)<=1 and len(wh)<=1:
                if wh:ids=wh+[i for i in ids if i not in wh]
                if neg:
                    n=neg[0];ids.remove(n)
                    if ct[n]:
                        ids.insert(ids.index(aux[0])+1,n)
                        if values[l+n]=='not':values[l+n]="n't"
                    else:ids.insert(ids.index(1),n)
        words=[values[l+i]for i in ids]
        order.append(ids);out.append(' '.join(words)if all(words)else None)
    return dict(order=order,out=out,values=values)

def read_packet(z,load,read,guard):
    assert set(z)=={'P','backup','clitic','offset','kind','neg','modes'}
    c=z.pop('clitic')
    g=z['P'][:,192:].argmax(1)
    assert read(1094,'grammar')['tags'][47]=='WRB'
    saved=dict(process(dict(z),load,read,guard))
    yield 'old',saved['front']
    yield 'order',fix(z,saved['front'],c,g)
    yield 'exchange',fix(z,saved['exchange'],c,g)
