"""Context and form are distinct from the shared semantic basis."""
import numpy as np
from components_ed_v1096 import unit

def packet(q,x,o,guard):
    # Leave every same-root mention out, including differently inflected forms.
    n=len(x);site=np.arange(n);s=np.repeat(np.arange(len(o)-1),np.diff(o))
    assert len(s)==n
    cnt=q['counts'];lex=np.vstack([q['lex'],np.zeros((1,96),'f')])
    ctx=np.zeros((n,96),'f')
    w=np.r_[np.clip(np.log(cnt.sum()/np.maximum(cnt,1))-4,0,6),0].astype('f')
    for d in (-1,1,-2,2,-3,3,-4,4,-5,5):
        guard()
        ix=np.flatnonzero((site+d>=o[s])&(site+d<o[s+1]))
        ix=ix[x[ix]!=x[ix+d]]
        for i in range(0,len(ix),8192):
            a=ix[i:i+8192];b=x[a+d];ctx[a]+=lex[b]*(w[b,None]/abs(d)**.45)
    return unit(ctx)
def compose(q,idx,c):
    prior=q['soft'][idx].copy();prior[idx<0]=0
    # Similarity with an anchor's associative half. Let context open new components.
    c=unit(c)
    cue=np.maximum(c@unit(q['D'][:,96:]).T-.12,0.)
    out=unit(prior*(.25+4*cue)+.3*unit(cue))
    return prior,unit(cue),out
