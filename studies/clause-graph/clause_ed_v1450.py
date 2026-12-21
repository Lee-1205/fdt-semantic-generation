"""Matrix and embedded operators remain separate in the directed packet."""
import numpy as np
from components_ed_v1096 import unit
from clause_ed_v1423 import extend as simple,join
from scope_ed_v1416 import decode
def surface(v,read,load,tick,resolve=True):
    # Infer the root from projected membership. Use unambiguous or strongly supported train inflections.
    g=read(1094,'grammar')
    inv={}
    for key,lemma in g['forms'].items():
        w,tag=key.split('|')
        if tag in ('VBD','VBP','VBZ'):
            inv.setdefault((lemma,tag),set()).add(w)
    R=load(1222,'map')['R'];W=load(1096,'model')['lex'];roots=read(1096,'roots')
    out=[None]*len(v)
    ix=np.flatnonzero(v[:,:192].any(1))
    for k in range(0,len(ix),192):
        j=ix[k:k+192];tick()
        sim=unit(v[j,:192]@R)@W.T
        assert np.isfinite(sim).all()
        row=np.arange(len(j));best=sim.argmax(1);mx=sim[row,best]
        sim[row,best]=-2.
        for pos in np.flatnonzero((mx>.70)&(mx-sim.max(1)>.02)):
            word=roots[best[pos]];i=j[pos]
            if v.shape[1]==241 and v[i,192:].any():
                tag=g['tags'][v[i,192:].argmax()]
                if tag in ('VBD','VBZ','VBP'):
                    candidates=inv.get((word,tag),set())
                    if len(candidates)==1:word=next(iter(candidates))
                    elif resolve and len(candidates)>1:
                        counts=sorted([(g['seen'][w][g['tags'].index(tag)],w) for w in candidates], reverse=True)
                        word=counts[0][1] if counts[0][0]>=max(4,4*sum(a for a,_ in counts[1:])) else None
                    else:word=None
            out[i]=word
    return out


def extend(z,y,t,m,load,read,tick,attributes):
    base={k:v for k,v in m.items()if k!='matrix'}
    d=simple(z,y,t,base,load,read,tick)
    aux=m['matrix'];sender=m['sender'];enabled=m['enabled']
    assert aux.shape==(len(sender),2,241) and not aux[~enabled].any()
    assert (aux[:,0].any(1)|~aux[:,1].any(1)).all()
    inner=list(d['local']);d['old']=d['normal']
    # Only the matrix channels change in the first two interventions.
    def draw(S,resolve=True):
        return np.array(surface(S.reshape(-1,241),read,load,tick,resolve),object).reshape(len(S),S.shape[1])
    lex=draw(sender);operators=draw(aux)
    cop=attributes['cop'];degree=surface(attributes['degree'],read,load,tick)
    rules=read(1317,'reader')
    def combine(nouns,child,drop=False):
        out=list(child)
        for i in np.flatnonzero(enabled):
            actor,pred,mark=nouns[i]
            parts=[actor]
            if cop[i]:
                gram=rules['tags'][aux[i,0,192:].argmax()]
                key='be|'+gram+'|'+str(int(attributes['short'][i]))
                form=rules['inflect'].get(key+'|'+str(actor),rules['inflect'].get(key))
                parts.append(form[0] if form else None)
            elif aux[i,0].any():parts.append(operators[i,0])
            if aux[i,1].any() and not drop:parts.append(operators[i,1])
            if attributes['degree'][i].any():parts.append(degree[i])
            parts.append(pred)
            if t['kind'][i] in (3,5):
                if not child[i] or child[i].split()[0]!=mark:parts.append(None)
            else:parts.append(mark)
            parts.append(child[i])
            out[i]=' '.join(parts) if all(parts) else None
        return out
    d['unique']=combine(draw(sender,False),inner)
    d['normal']=combine(lex,inner)
    d['affirm_matrix']=combine(lex,inner,True)
    subj=sender.copy()
    ix=np.flatnonzero(enabled)
    subj[ix,0]=np.roll(subj[ix,0],1,axis=0)
    d['swap_reporter']=combine(draw(subj),inner)
    # Delete only a complement's signed modifier in the numeric packet.
    # No word lookup or surface editing.
    suppressed=t['suppress'].copy()
    for i in ix:
        b,e=z['offset'][i:i+2]
        # Preserve the normal marker ownership when removing child polarity.
        marker=sender[i,2,:192]
        suppressed[b+3:e]|=(z['kind'][b+3:e]==15)&(z['P'][b+3:e,:192]@marker>.999)
        if t['kind'][i] in (0,5) and not m['modal'][i].any():
            suppressed[b+3:e]|=z['neg'][b+3:e]
    no_child=decode(z,y,dict(t,suppress=suppressed),load,read,tick)['normal']
    d['affirm_child']=combine(lex,[no_child[i] if enabled[i] and not m['modal'][i].any() else inner[i] for i in range(len(inner))])
    return d
