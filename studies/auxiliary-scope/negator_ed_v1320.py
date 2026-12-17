"""Normalize an informal negator only inside a predicted auxiliary construction.
The output short and reduced features encode surface choice only."""
import numpy as np
from auxiliary_ed_v1317 import compose,flat
from residual_ed_v1165 import project
def key(load,read,guard):
    j=read(1096,'roots').index('not')
    with load(1165,'codes') as c:
        return project(c['address'][[j]],c['mass'][[j]],load(1113,'bank')['B'],guard)[0]
def parse(z,a,raw,load,read,guard):
    t=read(1317,'map')
    z,style,ok=compose(z,a,raw,load(1317,'table')['root'],t,guard)
    Z={k:v.copy() for k,v in z.items()}
    w=[flat(u) for row in raw for u in row]
    n=key(load,read,guard);rb=t['tags'].index('RB')
    tiny=np.zeros(len(z['kind']),bool)
    for l,r in zip(z['offset'],z['offset'][1:]):
        aux={a['site'][i] for i in range(l+3,r) if z['kind'][i] in (13,14)}
        for j in range(l+3,r):
            k=a['site'][j]
            if z['kind'][j]!=15 or k-1 not in aux or w[k] not in ('nt',"n't"): continue
            if w[k]=='nt' and a['tags'][k]!=rb:continue
            Z['neg'][j]=Z['clitic'][j]=True
            tiny[j]=w[k]=='nt'
            Z['P'][j]=0;Z['P'][j,:192]=n;Z['P'][j,192+rb]=1
            Z['backup'][j]=0
    return Z,dict(**style,tiny=tiny)
