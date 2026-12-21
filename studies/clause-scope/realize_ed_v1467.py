"""Render from projected features and role structure. No source spellings, addresses or lengths."""
import numpy as np
from read_ed_v1102 import unit

class Receiver:
    def __init__(self,read,load):
        self.roots=read(1096,'roots');self.arcs=read(1317,'reader')['inflect']
        self.g=read(1094,'grammar');self.R=load(1222,'map')['R'];self.W=load(1096,'model')['lex']
        self.forms={}
        for key,root in self.g['forms'].items():
            w,t=key.split('|')
            self.forms.setdefault((root,t),[]).append((self.g['seen'][w][self.g['tags'].index(t)],w))
    def realize(self,x,tick):
        assert set(x)=={'core','extra','overflow'}
        core=x['core'];b=len(core);assert core.shape==(b,6,241) and x['extra'].shape==(b,6,2,3,241)
        fields=np.concatenate([x['extra'][:,:,0],core[:,:,None,:],x['extra'][:,:,1]],2)
        v=fields.reshape(-1,241);mask=v.any(1);I=np.flatnonzero(mask)
        y=np.full(len(v),'',object);y[I]=None
        for j in range(0,len(I),128):
            tick();ii=I[j:j+128]
            z=unit(v[ii,:192]@self.R)@self.W.T
            assert np.isfinite(z).all()
            a=np.arange(len(ii));sel=z.argmax(1);mx=z[a,sel];z[a,sel]=-2
            for r in np.flatnonzero((mx>.70)&(mx-z.max(1)>.02)):
                n=ii[r];word=self.roots[sel[r]];tag=self.g['tags'][v[n,192:].argmax()]
                if tag in ('VBD','VBP','VBZ','VBG','VBN','NNS'):
                    c=sorted(self.forms.get((word,tag),[]),reverse=True)
                    if word=='be' and tag in ('VBP','VBD','VBZ'):
                        u=(n//42)*42+(0 if n%42<21 else 21)+3
                        key='be|'+tag+'|0'
                        f=self.arcs.get(key+'|'+str(y[u]),self.arcs.get(key))
                        word=f[0] if f else None
                    elif c and (len(c)==1 or c[0][0]>=4*sum(t for t,_ in c[1:])):word=c[0][1]
                    elif tag!='VBP':word=None
                if word in ("n't","n\u2019t"):word='not'
                y[n]=word
        y=y.reshape(b,6,7)
        out=[]
        for i,row in enumerate(y):
            missing=any(not word for word in row[:,3])
            complete=not(missing or None in row or x['overflow'][i])
            out.append(dict(head=row[:,3].tolist(),parts=row.tolist(),
                text=' '.join(w for w in row.ravel() if w) if complete else None))
        return out
