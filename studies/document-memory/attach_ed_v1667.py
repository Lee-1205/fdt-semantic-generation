import numpy as np
from link_ed_v1463 import Evidence
def speaker_memory(load,read,src,tick):
    z=dict(load(src,'all'))
    m=dict(load(src,'subjects'))
    a=Evidence(z,read(1144,'classes'))
    out=[]
    for i,(l,h)in enumerate(zip(a.o,a.o[1:])):
        if not i%128:tick()
        u=np.arange(l,h)
        # Marginalize over possible heads. A high subject probability inside a
        # complement is discounted when it does not attach to the clause root.
        dependent=np.repeat(u,len(u));heads=np.tile(u,len(u))
        attach=a.arc(dependent,heads).reshape(len(u),len(u))
        root=a.rel['root'][u]
        sub=a.rel['nsubj'][u]
        support=attach@root
        score=sub*(support+.005)
        out.append([int(score.argmax()),int(sub.argmax()),int(root.argmax())])
    o=load(src,'memory')['o']
    r=np.array(out)[m['mapping']]+o[:-1,None]
    assert np.array_equal(r[:,1],m['who'])
    assert np.all((r>=o[:-1,None])&(r<o[1:,None]))
    return r
