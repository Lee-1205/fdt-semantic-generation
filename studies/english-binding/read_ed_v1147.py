"""Read recovered roles only from model scores and sentence-local packets."""
import numpy as np
from project_ed_v1136 import project
from realize_ed_v1137 import realize

def binding(q,o):
    # The threshold was specified before training. Weighted score, not calibrated probability.
    size=np.diff(o);sid=np.repeat(np.arange(len(size)),size)
    edges=q['indices'];values=q['scores']
    assert len(edges)==len(sid)and np.isfinite(values).all()
    ctr=np.flatnonzero((size[sid]>=3)&(q['logit']>=np.log(3)))
    # Assign the highest distinct joint pair, with deterministic tie handling.
    i=edges[ctr];v=values[ctr]
    same=i[:,0,0]==i[:,1,0]
    alt=(v[:,:,0]-v[:,:,1]).argmin(1)
    selected=np.zeros_like(i[:,:,0])
    selected[np.arange(len(ctr)),alt]=same
    out=np.take_along_axis(i,selected[:,:,None],2)[:,:,0]+o[sid[ctr],None]
    h=np.column_stack([sid[ctr],out[:,0],ctr,out[:,1]])
    assert np.all(sid[h[:,1:]]==h[:,0,None])and np.all(np.diff(np.sort(h[:,1:],axis=1),axis=1)>0)
    return h

def express(X,extra,U,H,rules,V,new,guard):
    # Identical output logic to V1136 + V1142, evaluated on finite role states only.
    z=project(X,U,H,rules,guard)
    add=(np.linalg.norm(extra,axis=2)>1.e-6)
    assert not (add&z['ready']).any()
    tags=X[:,:,192:241].argmax(2)
    score=extra@new['W'].T
    match=(score>=.99)&(tags[:,:,None]==new['G'])
    votes=np.where(match,new['count'],0)
    ok=(votes.max(2)>0)&add
    r=dict(z,keep=z['keep']|ok,choice=np.where(ok,new['out'][votes.argmax(2)],z['choice']))
    return realize(r,V),r['keep'],np.where(r['use'],r['spell'],V[r['choice']])
