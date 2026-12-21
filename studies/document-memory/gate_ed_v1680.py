"""Main-clause binding. Scoring uses frozen dependency probabilities only."""
import numpy as np
from link_ed_v1463 import Evidence
METHODS=['local','attachment','competition','logistic']
def analysis(z,cls,tick):
    a=Evidence(z,cls)
    features=[];picks=[]
    for i,(l,h)in enumerate(zip(a.o,a.o[1:])):
        if not i%256:tick()
        u=np.arange(l,h);n=len(u)
        dep=np.repeat(u,n);head=np.tile(u,n)
        attach=a.arc(dep,head).reshape(n,n)
        reverse=a.arc(head,dep,1).reshape(n,n)
        root=a.rel['root'][u];sub=a.rel['nsubj'][u]
        support=attach@root
        base=sub*(support+.005)
        # Soft relaxation. If all other subject probabilities vanish,
        # each candidate's support correction tends to one.
        rivals=1-np.exp(np.log1p(-np.minimum(sub,.99999)).sum()-np.log1p(-np.minimum(sub,.99999)))
        soft=sub*((1.-rivals)+rivals*(support+.005))
        comp=sub.sum()-sub
        dist=np.abs(np.arange(n)-root.argmax())
        log=lambda x:np.log(.005+np.maximum(x,0))
        features.append(np.column_stack([np.ones(n),sub,log(sub),support,log(support),reverse@root,log(reverse@root),
            root,comp,np.minimum(comp,1),sub*rivals,support*rivals,log(support)*rivals,
            np.log1p(dist),np.arange(n)<root.argmax(),a.pos['NOUN'][u],a.pos['PROPN'][u],a.pos['PRON'][u],
            a.rel['expl'][u],a.rel['nsubj:pass'][u]]))
        picks.append([sub.argmax(),base.argmax(),soft.argmax()])
    return np.vstack(features),np.array(picks),a

def infer(z,cls,tick,fit):
    X,q,a=analysis(z,cls,tick)
    score=X@fit
    assert np.isfinite(score).all()
    learned=np.array([score[l:r].argmax() for l,r in zip(a.o,a.o[1:])])
    return np.column_stack([q,learned])+a.o[:-1,None]

def speaker_memory(load,read,src,tick):
    z=dict(load(src,'all'));m=dict(load(src,'subjects'))
    r=infer(z,read(1144,'classes'),tick,load(1680,'fit')['coef'])
    o=load(src,'memory')['o']
    out=(r-z['o'][:-1,None])[m['mapping']]+o[:-1,None]
    assert np.array_equal(out[:,0],m['who']) and np.all(out<o[1:,None])
    return out
