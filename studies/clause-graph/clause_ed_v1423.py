"""Language output from anonymous typed propositions and directed complement edges.
All selection of speech-act, speaker, embedded argument and operator happens in E.
No access here to positions, input words, row identifiers, references or flags from a scorer.
"""
import numpy as np
from components_ed_v1096 import unit
from scope_ed_v1416 import decode
from lexeme_ed_v1224 import realize

def surface(v,read,load,tick):
    # Infer the root from projected membership. Use only unambiguous train inflections.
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
                    word=next(iter(candidates)) if len(candidates)==1 else None
            out[i]=word
    return out

def join(events,components):
    # One outgoing edge per node, no links across unrelated components.
    parents=set();nextedge={}
    for edge,keys in components:
        for (a,b),word in zip(edge,keys,strict=True):
            assert 0<=a<b<len(events) and a not in nextedge and b not in parents
            nextedge[a]=(b,word);parents.add(b)
    groups=[];used=set()
    for i in range(len(events)):
        if i in parents:continue
        ids=[i];used.add(i);parts=[events[i]]
        while i in nextedge:
            i,word=nextedge[i]
            assert i not in used
            used.add(i);parts.extend([word,events[i]]);ids.append(int(i))
        groups.append([ids,' '.join(parts) if all(parts) else None])
    assert len(used)==len(events)
    return groups

def extend(z,y,t,m,load,read,tick):
    assert set(m)=={'sender','enabled','modal','nodes','V'}
    assert m['sender'].shape==(len(t['kind']),3,241)
    on=m['enabled'];sender=m['sender']
    assert not sender[~on].any()
    modal=surface(m['modal'],read,load,tick)
    fixes=[]
    # Move recognized WH operators out of the child when already present
    # as a modifier. Do not retain two independent copies of one marker.
    sup=t['suppress'].copy()
    for j in np.flatnonzero(on):
        b,e=z['offset'][j:j+2];v=sender[j,2,:192]
        if not v.any():continue
        sup[b+3:e]|=(z['kind'][b+3:e]==15)&(z['P'][b+3:e,:192]@v>.999)
    d=decode(z,y,dict(t,suppress=sup),load,read,tick)
    output=list(d['normal'])
    for i in np.flatnonzero(m['modal'].any(1)):
        assert t['kind'][i] in (3,5)
        line=output[i]
        if line and modal[i]:
            words=line.split()
            words.insert((3 if t['kind'][i]==3 else 1)+1,modal[i])
            output[i]=' '.join(words)
        else:output[i]=None
    def attach(P):
        words=surface(P.reshape(-1,241),read,load,tick)
        out=list(output)
        for i in np.flatnonzero(on):
            actor,pred,mark=words[3*i:3*i+3]
            parts=[actor,pred]
            if not (actor and pred and mark and out[i]):
                out[i]=None;continue
            if t['kind'][i] in (3,5):
                if out[i].split()[0]!=mark:out[i]=None;continue
            else:parts.append(mark)
            out[i]=' '.join(parts+[out[i]])
        return out
    alt=sender.copy();ix=np.flatnonzero(on)
    alt[ix,0]=np.roll(alt[ix,0],1,axis=0)
    result=attach(sender);swap=attach(alt)
    changed=sender.copy();changed[:,0]=0
    masked=attach(changed)
    assert all(masked[i] is None for i in ix)
    wh=surface(m['V'],read,load,tick)
    return dict(local=output,normal=result,swap_reporter=swap,no_reporter=masked,
                boundary=wh,zero_deny=d['zero'])
