"""Render from projected features and role structure. No source spellings, addresses or lengths."""
import numpy as np
from read_ed_v1102 import unit

class TenseReader:
    def __init__(self,read,load):
        self.roots=read(1096,'roots');self.arcs=read(1317,'reader')['inflect']
        self.g=read(1094,'grammar');self.R=load(1222,'map')['R'];self.W=load(1096,'model')['lex']
        self.prototypes=load(1506,'fit')['right']
        self.names=read(1140,'keys')
        self.forms={}
        for key,root in self.g['forms'].items():
            w,t=key.split('|')
            self.forms.setdefault((root,t),[]).append((self.g['seen'][w][self.g['tags'].index(t)],w))
    def realize(self,x,tick,edits=None):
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
                    elif tag=='VBD' and not c:
                        part=self.forms.get((word,'VBN'),[])
                        word=part[0][1] if len(part)==1 and part[0][1].endswith('ed') else None
                    elif tag!='VBP':word=None
                if word in ("n't","n\u2019t"):word='not'
                y[n]=word
        y=y.reshape(b,47)
        out=[]
        if edits is not None:
            for i,j in zip(*np.where(edits['genitive'])):
                y[i,j]="'s" if v[i*47+j,192:].argmax()==self.g['tags'].index('POS') else None
            for i,j in zip(*np.where(edits['context'])):
                tick();z=self.prototypes@v[i*47+j,:192];win=int(z.argmax())
                y[i,j]=self.names[win] if z[win]>.70 and z[win]-np.partition(z,-2)[-2]>.02 else None
            for i,j in zip(*np.where(edits['plural'])):
                if y[i,j]:
                    w=y[i,j]
                    y[i,j]=(w[:-1]+'ies' if len(w)>1 and w.endswith('y') and w[-2] not in 'aeiou' else w+('es' if w.endswith(('s','x','z','ch','sh')) else 's'))
            group=np.concatenate([edits[k]for k in ('prefix','pp','attribute','degree')],1).reshape(-1,241)
            ix=np.flatnonzero(group.any(1));val=np.full(len(group),'',object)
            if len(ix):
                a={k:np.zeros((len(ix),)+w.shape[1:],w.dtype) for k,w in x.items()}
                a['core'][:,0]=group[ix]
                val[ix]=[p['head'][0] for p in self.realize(a,tick)]
            val=val.reshape(b,9)
        for i,z in enumerate(y):
            row=z[:42].reshape(6,7);pre=[[]for _ in range(6)]
            valid=True
            if edits is not None:
                valid=None not in val[i]
                for k,r in enumerate([1,4]):
                    affix=val[i,k]
                    if affix and row[r,3]:row[r,3]=affix+'-'+row[r,3]
            for j in range(6):
                words=list(row[j])
                if j in (1,4):
                    before,after=x['negative'][i,int(j==4)]
                    tense=edits['finite'][i,int(j==4)] if edits is not None else 0
                    if tense and words[3]:
                        if before:words[0]=['','do','does','did'][tense]
                        elif tense!=1:
                            morph='VBZ'if tense==2 else 'VBD'
                            variants=sorted(self.forms.get((words[3],morph),[]),reverse=True)
                            if variants and (len(variants)==1 or variants[0][0]>=4*sum(t for t,_ in variants[1:])):
                                row[j,3]=words[3]=variants[0][1]
                            else:valid=False
                    if after:words.insert(4,'not')
                    if before:words.insert(1 if words[0] else 0,'not')
                if j==0:words=[z[45],z[44]]+words
                if j==5:words=[z[42],z[43]]+words+[z[46]]
                if edits is not None and valid:
                    if j==0:words+=list(val[i,2:5])
                    if j==2 and edits['alternative'][i]:
                        if row[j,3]=='whether':words+=['or','not']
                        else:valid=False
                    if j==5:
                        if any(val[i,7:]):
                            if any(words[0:2]) or not all(val[i,7:]):valid=False
                            else:words[2:2]=list(val[i,7:])
                        if edits['quoted'][i]==1:words[5:6]=['"',words[5],'"']
                        elif edits['quoted'][i]==2:
                            if not all(val[i,5:7]):valid=False
                            else:words[5:5]=['"',*val[i,5:7],'"']
                pre[j]=[w for w in words if w!='']
            complete=valid and not(x['overflow'][i] or None in z or any(not word for word in row[:,3]))
            out.append(dict(head=row[:,3].tolist(),parts=pre,
                text=' '.join(w for p in pre for w in p) if complete else None))
        return out

    def decode(self,d,tick):
        # Natural branch only. Do not flatten embedded parenthetical-event graphs.
        assert not len(d['sub']) and not d['modifier'].any()
        return self.realize({k:d[k]for k in ('core','extra','overflow','negative','recipient','qualifier','opener','temporal','trailing')},tick,d)
