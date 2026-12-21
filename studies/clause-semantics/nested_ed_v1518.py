"""Read a graph in isolation. Subordinate modifiers compose with the parent and child."""
import numpy as np
from realize_ed_v1472 import Receiver

def describe(d,reader,tick):
    # Only repeated numeric event frames share a decode. No text enters the cache.
    events=d['sub']
    frames,idx=np.unique(events.reshape(len(events),-1),axis=0,return_inverse=True)
    x={k:np.zeros((len(frames),)+d[k].shape[1:],d[k].dtype)for k in ('core','extra','overflow','negative','recipient','qualifier','opener','temporal','trailing')}
    sub=dict(x,modifier=np.zeros((len(frames),3,241),'f'),sub=frames.reshape(-1,10,241),owner=np.arange(len(frames)),repeat=np.ones(len(frames),'i'))
    y=realize(sub,reader,tick)
    desc=[[] for _ in d['core']]
    for i,k in enumerate(idx.reshape(-1)):
        entry=y[k]['aside'];j=d['owner'][i]
        if not entry or desc[j] is None:desc[j]=None
        else:desc[j].extend(entry*int(d['repeat'][i]))
    return desc

def render(d,desc,net,tick):
    view={k:v for k,v in d.items()if k not in ('sub','owner','repeat')}
    view['sub']=d['sub'][:0]
    out=net.decode(view,tick)
    return [' '.join([w for p in x['parts'][:3]for w in p]+event+[w for p in x['parts'][3:]for w in p])
            if x['text']and event is not None else None for x,event in zip(out,desc,strict=True)]

def realize(d,net,tick,overrides=None):
    x={k:v for k,v in d.items()if k not in ('modifier','sub','owner','repeat')}
    if overrides is not None:x.update(overrides)
    base=net.realize(x,tick)
    events=d['sub'];N=len(base);b=len(events)
    # Decode typed attributes with the same projection, G and inflection tables as the backbone.
    groups=np.concatenate([d['modifier'].reshape(-1,241),events.reshape(-1,241)])
    present=np.flatnonzero(groups.any(1))
    token=np.full(len(groups),'',object)
    if len(present):
        m=len(present)
        # Reuse only the actual lexical projection in the first slot, never the assembled phrase.
        z={k:np.zeros((m,)+v.shape[1:],v.dtype)for k,v in x.items()}
        z['core'][:,0]=groups[present]
        token[present]=[a['head'][0]for a in net.realize(z,tick)]
    mod=token[:N*3].reshape(N,3);sub=token[N*3:].reshape(b,10)
    desc=[[] for _ in base];invalid=np.zeros(N,'?')
    for j,s in enumerate(d['owner']):
        phrase=[]
        for k in [0,1,2,3,4,9,5,6,7,8]:
            w=sub[j,k]
            if k in (3,7)and events[j,k].any():
                # Singular noun phrase. Enforce consistent agreement using a learned singular pronoun paradigm.
                tag=net.g['tags'][events[j,k,192:].argmax()]
                from read_ed_v1102 import unit
                sim=unit(events[j,k:k+1,:192]@net.R)@net.W.T
                if net.roots[int(sim.argmax())]!='be' or sim.max()<.70:
                    invalid[s]=True
                elif tag in ('VBD','VBZ'):
                    f=net.arcs.get('be|'+tag+'|0|it')
                    if f:w=f[0]
            if w is None:invalid[s]=True
            elif w:phrase.append(w)
        if phrase and not invalid[s]:
            desc[s].extend((phrase+[','])*int(d['repeat'][j]))
    for i,y in enumerate(base):
        y['aside']=desc[i];y['modifier']=mod[i].tolist()
        if invalid[i] or None in mod[i]:y['text']=None
        if y['text']:
            y['text']=' '.join([w for p in y['parts'][:3]for w in p]+desc[i]+[w for p in y['parts'][3:]for w in p]+[w for w in mod[i]if w])
    return base
