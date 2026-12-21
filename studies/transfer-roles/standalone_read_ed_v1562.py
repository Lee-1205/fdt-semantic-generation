"""Lexicalize numeric slots and realize a restricted English clause grammar.
Only vocabulary-level weights, morphology and independently induced name prototypes.
"""
import numpy as np
from components_ed_v1096 import unit
from collections import defaultdict

class Output:
    def __init__(self,read,load):
        self.W=load(1096,'model')['lex'];self.vocab=read(1096,'roots')
        self.base=load(1096,'model')['vec']
        self.R=load(1222,'map')['R']
        self.extra=read(1553,'keys');self.T=load(1553,'names')['right']
        self.rules=defaultdict(list);self.exceptions=defaultdict(list)
        g=read(1094,'grammar')
        for k,w in g['forms'].items():
            text,tag=k.split('|')
            self.rules[w,tag].append((g['seen'][text][g['tags'].index(tag)],text))
        for k,base in g['irregular'].items():
            text,family=k.split('|')
            if family=='v'and len(base)==1:self.exceptions[base[0]].append(text)
    def form(self,base,tag):
        if not base:return None
        choices=sorted(self.rules[base,tag],reverse=True)
        if choices:
            if len(choices)==1 or choices[0][0]>=4*sum(n for n,_ in choices[1:]):return choices[0][1]
            return None
        if tag=='NNS':
            if base.endswith('y') and base[-2:-1]not in 'aeiou':return base[:-1]+'ies'
            return base+('es' if base.endswith(('s','sh','ch','x','z'))else 's')
        ex=self.exceptions[base]
        if len(ex)==1:return ex[0]
        if ex:return None
        if base.endswith('y') and base[-2:-1]not in 'aeiou':return base[:-1]+'ied'
        return base+('d' if base.endswith('e')else 'ed')
    def readout(self,packet,tick):
        assert set(packet)=={'roles','names','style','valid','detail','scope'}
        X=packet['roles'];n=len(X);assert X.shape==(n,9,192)
        assert packet['names'].shape==(n,9) and packet['style'].shape==(n,4)
        # Use each distinct vector only once per run. No per-row lookup or retained cache.
        X=np.concatenate([X,packet['detail']],1)
        names=np.pad(packet['names'],((0,0),(0,4)))
        unique,back=np.unique(np.column_stack([names.ravel(),X.reshape(-1,192)]),axis=0,return_inverse=True)
        active=unique[:,1:].any(1);out=np.full(len(unique),'',object)
        out[active]=None
        for channel,W,keys in [(0,self.W,self.vocab),(1,self.T,self.extra)]:
            selected=np.flatnonzero(active&(unique[:,0]==channel))
            for j in range(0,len(selected),128):
                tick()
                ix=selected[j:j+128]
                z=unique[ix,1:]
                if channel==0:z=unit(z@self.R)
                score=z@W.T
                r=np.arange(len(score));w=score.argmax(1);mx=score[r,w];score[r,w]=-2
                ok=(mx>.70)&(mx-score.max(1)>.02)
                if channel==0 and not ok.all():
                    tick()
                    shadow=unique[ix,1:]@self.base.T
                    winner=shadow.argmax(1);best=shadow[r,winner];shadow[r,winner]=-2
                    ok|=(w==winner)&(mx>.70)&(best>.70)&(best-shadow.max(1)>.02)
                for t in np.flatnonzero(ok):
                    out[ix[t]]=keys[w[t]]
        return out[back.reshape(-1)].reshape(n,13)
    def decode(self,packet,tick):
        terms=self.readout(packet,tick);sent=[]
        for i,(words,style,ok) in enumerate(zip(terms,packet['style'],packet['valid'])):
            if i%256==0:tick()
            reporter,speech,mark,origin,destination,verb,noun,amount,date,adj,oa,da,da_time=words
            standalone,need_amount,*extras=packet['scope'][i]
            incoming,order,negative,plural=style
            actor,other=(destination,origin)if incoming else (origin,destination)
            if not ok or None in words or not all((actor,verb,noun)) or (not standalone and not all((reporter,speech,mark,amount))) or (need_amount and not amount) or any(a and not b for a,b in zip(extras,words[9:])):
                sent.append(None);continue
            # Past agreement, verbal morphology, noun phrase, argument and adjunct placement.
            item=[v for v in (amount,adj)if v]+[self.form(noun,'NNS')if plural else noun]
            if oa and origin:origin=oa+' '+origin
            if da and destination:destination=da+' '+destination
            actor,other=(destination,origin)if incoming else (origin,destination)
            if date and da_time:date=da_time+' '+date
            pp=[('from' if incoming else 'to'),other]if other else []
            if order in (2,3):
                vp=[('were' if plural else 'was')]+(['not'] if negative else [])+[self.form(verb,'VBN')]
                agent=['by',actor]
                dep=item+vp+(agent+pp if order==2 else pp+agent)
            else:
                vp=['did','not',verb] if negative else [self.form(verb,'VBD')]
                if order==1 and (not other or incoming):
                    sent.append(None);continue
                dep=[actor]+vp+([other]+item if order==1 else item+pp)
            words=([]if standalone else [reporter,self.form(speech,'VBD'),mark])+dep+([date] if date else [])
            sent.append(' '.join(words) if all(words) else None)
        return sent
