"""V1193. Conservative consistency check at realization. Output tokens, tags
and TRAIN-only inflections. Never open the source, identities or attachments."""
import numpy as np
from scope_ed_v1189 import read_packet

def canonical(v,t,g):
    if not v or t!='NN' or not v.isascii() or not v.isalpha():return v
    d=g['forms']
    # NN and NNS readings may coexist. Prefer direct singular evidence when available.
    one=d.get(v+'|NN')
    if one==v:return v
    if one and v in g['known']:return v
    cand=one or d.get(v+'|NNS')
    if not cand or not cand.isalpha() or not cand.isascii() or 'n'not in g['known'].get(cand,[]):return v
    return cand

def repair(z,y,g,swap=False):
    ix=np.arange(len(z['P']))
    h=z['offset'][:-1]
    if swap:ix[h],ix[h+2]=ix[h+2],ix[h]
    tags=z['P'][ix,192:241].argmax(1)
    w=[canonical(v,g['tags'][t],g) for v,t in zip(y['values'],tags,strict=True)]
    assert all(bool(u)==bool(v)for u,v in zip(w,y['values']))
    text=[]
    for l,j in zip(h,y['order']):
        s=[w[l+k]for k in j]
        text.append(' '.join(s)if all(s)else None)
    return dict(order=y['order'],values=w,out=text)

def run(z,load,read,guard):
    g=read(1094,'grammar')
    for label,y in read_packet(dict(z),load,read,guard):
        yield label,y
        if label!='old':
            yield 'canonical'if label=='order'else 'counter',repair(z,y,g,label=='exchange')
