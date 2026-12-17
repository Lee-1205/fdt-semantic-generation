"""Apply numeric operator precedence independently of token identity or source offsets."""
import numpy as np
from canonical_ed_v1193 import run

def order_packet(z,y,flip=False):
    modes=z['modes']
    order=[];out=[]
    for j,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
        pos=list(y['order'][j]);k=z['kind'][l:r];edge=z['scope'][l:r];neg=z['neg'][l:r]
        def move(xs,head):
            assert head not in xs
            pos[:]=[p for p in pos if p not in xs]
            at=pos.index(head);pos[at:at]=xs
        if edge.any():
            # A frame word belongs outside the finite clause.
            frames=[p for p in pos if edge[p] in (1,6)]
            pos=frames+[p for p in pos if p not in frames]
            # Restrictions on an object precede its nominal phrase.
            obj=[p for p in pos if edge[p]==5]
            if obj:move(obj,next(p for p in pos if p==2 or k[p]in(21,23,25,27,29)))
            mod=[p for p in pos if edge[p]in(2,3,4)]
            if mod:
                assert len(mod)==1
                if edge[mod[0]]==4:
                    move(mod,1)
                else:
                    pol=[p for p in pos if neg[p] and k[p]==15]
                    assert len(pol)==1
                    move(pol+mod if (edge[mod[0]]==2)^flip else mod+pol,1)
        seq=[y['values'][l+p]for p in pos]
        order.append(pos);out.append(' '.join(seq) if all(seq)else None)
    return dict(values=y['values'],out=out,order=order)

def reverse_storage(z):
    # Permute all pre-verbal adverb rows in a scoped clause, and their metadata together.
    idx=np.arange(len(z['kind']))
    for j,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
        if not np.any((z['scope'][l:r]>=2)&(z['scope'][l:r]<=4)):continue
        sel=l+np.flatnonzero(z['kind'][l:r]==15)
        idx[sel]=idx[sel[::-1]]
    return {k:v if k in ('modes','offset')else v[idx]for k,v in z.items()},idx

def decode(z,load,read,guard):
    assert set(z)=={'P','kind','offset','neg','modes','backup','clitic','scope'}
    old={k:v for k,v in z.items()if k!='scope'}
    for key,y in run(old,load,read,guard):
        if key=='canonical':
            yield 'default',y
            yield 'relation',order_packet(z,y)
            yield 'invert',order_packet(z,y,True)
        if key=='counter':
            yield 'exchange',order_packet(z,y)
