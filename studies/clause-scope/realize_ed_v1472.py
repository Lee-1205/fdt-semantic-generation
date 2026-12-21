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
        assert set(x)=={'core','extra','overflow','negative','recipient','qualifier','opener','temporal','trailing'}
        core=x['core'];b=len(core);assert core.shape==(b,6,241) and x['extra'].shape==(b,6,2,3,241)
        fields=np.concatenate([x['extra'][:,:,0],core[:,:,None,:],x['extra'][:,:,1]],2)
        v=np.concatenate([fields.reshape(b,42,241),x['recipient'][:,None],x['qualifier'][:,None],x['opener'][:,None],x['temporal'][:,None],x['trailing'][:,None]],1).reshape(-1,241);mask=v.any(1);I=np.flatnonzero(mask)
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
                        u=(n//47)*47+(0 if n%47<21 else 21)+3
                        key='be|'+tag+'|0'
                        f=self.arcs.get(key+'|'+str(y[u]),self.arcs.get(key))
                        word=f[0] if f else None
                    elif c and (len(c)==1 or c[0][0]>=4*sum(t for t,_ in c[1:])):word=c[0][1]
                    elif tag=='VBN' and not c:
                        past=self.forms.get((word,'VBD'),[])
                        word=past[0][1]if len(past)==1 and past[0][1].endswith('ed')else None
                    elif tag!='VBP':word=None
                if word in ("n't","n\u2019t"):word='not'
                y[n]=word
        y=y.reshape(b,47)
        out=[]
        for i,z in enumerate(y):
            row=z[:42].reshape(6,7);pre=[[]for _ in range(6)]
            for j in range(6):
                words=list(row[j])
                if j in (1,4):
                    before,after=x['negative'][i,int(j==4)]
                    if after:words.insert(4,'not')
                    if before:words.insert(1 if words[0] else 0,'not')
                if j==0:words=[z[45],z[44]]+words
                if j==5:words=[z[42],z[43]]+words+[z[46]]
                pre[j]=[w for w in words if w!='']
            complete=not(x['overflow'][i] or None in z or any(not word for word in row[:,3]))
            out.append(dict(head=row[:,3].tolist(),parts=pre,
                text=' '.join(w for p in pre for w in p) if complete else None))
        return out
