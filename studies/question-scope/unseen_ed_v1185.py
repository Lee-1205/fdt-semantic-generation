"""Train a tag reader for out-of-vocabulary forms without access to a surface ID.
Context is the first-pass parser's output; prediction never sees task labels."""
import numpy as np
from morph_ed_v1094 import Analyzer,propose
from components_ed_v1096 import unit
from collections import Counter
import hashlib

def fold(w):
    return int.from_bytes(hashlib.sha256(('1185:'+w.lower()).encode()).digest()[:4],'little')%5

def mask(g,held,words,labels,guard):
    # Build suffix estimates from the other types. Keep the corpus-wide transition prior.
    h=dict(g);h['seen']={k:v for k,v in g['seen'].items()if k not in held}
    h['forms']={k:v for k,v in g['forms'].items()if k.split('|')[0]not in held}
    c={k:np.array(v,dtype='f')for k,v in g['endings'].items()}
    for w in held:
        for j in range(1,min(4,len(w))+1):
            if w[-j:]in c:c[w[-j:]]-=np.asarray(g['seen'][w])
    h['endings']={k:y for k,y in c.items()if y.sum()>=3}
    return h

def features(g,lines,select,bank,guard):
    roots,B,soft=bank
    an=Analyzer(g);eye=np.eye(50,dtype='f')
    obs=[];forms=[];stem=[];sent=[];guess=[];raw=[]
    for si,tokens in enumerate(lines):
        if not si%96:guard()
        positions=[j for j,w in enumerate(tokens) if select(w)]
        if not positions:continue
        parse=an.parse(tokens)
        tags=[an.tags.index(t)for l,t in parse]
        for j in positions:
            w=tokens[j];k=w.lower()
            pos=[tags[j+d]if 0<=j+d<len(tags)else 49 for d in (-2,-1,0,1,2)]
            v=an.emissions(w)+np.log(an.pr)
            y=np.exp(v-v.max());y/=y.sum()
            flags=[w.istitle(),w.isupper(),w.islower(),j==0,j==1,j==2,j+2>=len(tags),
                   w.istitle()and j>0,len(w)<=3,len(w)<=5,len(w)>8,
                   'n'in g['known'].get(k,()),'v'in g['known'].get(k,())]
            obs.append(np.concatenate([eye[pos].ravel(),np.sqrt(y),flags]))
            forms.append(roots.get(k,-1));stem.append(roots.get(parse[j][0],-1))
            sent.append((si,j));guess.append(tags[j]);raw.append(k)
    def prior(ids):
        val=np.zeros((len(ids),192),'f')
        for i in range(0,len(ids),256):
            guard()
            sub=ids[i:i+256];p=soft[sub].copy();p[np.asarray(sub)<0]=0
            ranks=np.argpartition(-p,23,axis=1)[:,:24]
            val[i:i+len(sub)]=unit(np.einsum('ij,ijk->ik',np.take_along_axis(p,ranks,1),B[ranks]))
        return val
    a=np.asarray(obs,'f')
    # Expose conjunctions between orthographic type and local context.
    extra=(a[:,299:303,None]*a[:,None,50:200]).reshape(len(a),-1)
    x=np.column_stack([np.ones(len(a),'f'),a,extra*.5])
    assert x.shape[1]==913
    return np.column_stack([x,prior(forms)*1.5,prior(stem)]),np.asarray(guess,'i'),np.array(sent,'i'),raw

def infer(x,guess,W,margin):
    score=x@W
    choice=score.argmax(1)
    gap=score[np.arange(len(score)),choice]-score[np.arange(len(score)),guess]
    return np.where(gap>margin,choice,guess),gap

def scorefit(x,y):
    a=x.astype('d')
    normal=a.T@a
    normal.flat[::len(normal)+1]+=8.
    W=np.linalg.solve(normal,a.T@np.eye(49)[y])
    assert np.isfinite(W).all()
    return W.astype('f')
