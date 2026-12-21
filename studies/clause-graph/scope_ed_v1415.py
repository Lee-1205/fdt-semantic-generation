import numpy as np
from residual_ed_v1165 import project
from morph_ed_v1094 import propose
from collections import Counter
def build(load,read,guard,tick):
    g=read(1094,'grammar');roots=read(1096,'roots');index={w:i for i,w in enumerate(roots)}
    codes=dict(load(1165,'codes'));basis=load(1113,'bank')['B']
    info=read(1408,'fit');axis=load(1408,'axis')['P'][0]
    classes=read(1144,'classes')['rel']
    def infer(lines,a,z,u,o):
        raw=[v for row in lines for v in row]
        words=[v.lower().replace('\u2019',"'")for v in raw]
        tags=np.array(g['tags'])[u['tags']];rel=np.array(classes)[u['rel']]
        assert np.array_equal(o,np.r_[0,np.cumsum(list(map(len,lines)))])
        assert len(raw)==o[-1]==len(tags)==len(rel)
        m=len(a['h']);kind=np.zeros(m,'i1');deny=np.zeros((m,192),'f')
        link=np.zeros((m,5,192),'f');suppress=np.zeros(len(z['kind']),bool)
        touched=np.full(m,-1,'i');phrasal=np.zeros_like(deny)
        h=a['h'].copy();actor=np.zeros_like(deny)
        def vector(k):
            token=propose(words[k],tags[k],g)
            if token not in index:return np.zeros(192,'f')
            j=index[token]
            return project(codes['address'][[j]],codes['mass'][[j]],basis,guard)[0]
        starters={pair[0] for pair in info['fixed']}
        tick()
        for i,(row,l,v,r)in enumerate(a['h']):
            if i%128==0:guard()
            s=np.searchsorted(o,v,side='right')-1
            lo,hi=o[s:s+2]
            b,e=z['offset'][i:i+2];at=a['site'][b:e]
            if not lo<=l<v<r<hi:continue
            p=-1
            # Prefer the governor's particle over a predicted nominal governor
            # only if the emitted phrase would otherwise omit a typed particle.
            if v+2<r and tags[v+1]=='RP'and rel[v+1]=='compound:prt'and tags[v+2]=='DT'and v+1 not in at and 20 not in z['kind'][b:e]:
                phrasal[i]=vector(v+1)
            if v+1<r and words[v+1]in info['short']and tags[v].startswith('VB')and tags[v+1]=='RB'and tags[v+2] in ('DT','PRP$') and not any(z['neg'][j] and a['site'][j]!=v+1 for j in range(b+3,e)):
                kind[i]=1;p=v+1
            elif l>=lo+3 and tags[l-3]in ('-LRB-',',') and words[l-2]=='not'and words[l-1]in info['marks'] and rel[l-1]=='mark'and u['parent'][l-1]+u['o'][row]==v:
                p=l-2;kind[i]=2;link[i,0]=vector(l-1)
            elif l>lo and words[l-1]in starters and rel[l-1]=='mark':
                kind[i]=5;link[i,0]=vector(l-1)
            else:
                # Resolve fixed constructions before trusting a negative adverb
                # assigned to a subject slot. Require an adjacent unique actor.
                for k in (l-1,l):
                    if k<lo+2 or words[k]!='not' or words[k-2:k]not in info['fixed']:continue
                    if k==l:
                        if k+2!=v or not raw[k+1].istitle() or not vector(k+1).any():continue
                        actor[i]=vector(k+1);h[i,1]=k+1
                        suppress[b:e]|=(at==k+1)
                    p=k;link[i,0]=vector(k-2);link[i,1]=vector(k-1);kind[i]=3;break
                if p<0 and info['block']:
                    for k in range(r+2,min(hi-2,r+13)):
                        if words[k]!='not' or tags[k-1]!=','or tags[k+1]!='DT'or rel[k+1]!='det':continue
                        if any(t.startswith('VB')or t in ('MD','.',':','CC',',') for t in tags[r+1:k-1]):continue
                        # Parser cuts may separate the contrast from its governor.
                        # Parent indices are local to the determiner's own segment.
                        seg=np.searchsorted(u['o'],k+1,side='right')-1
                        q=int(u['o'][seg]+u['parent'][k+1])
                        if q not in (k+2,k+3) or q>=min(hi,u['o'][seg+1]) or tags[q]!='NN'or(q==k+3 and rel[k+2] not in ('compound','amod')):continue
                        if q+1<hi and tags[q+1]not in ('.',',',':','-RRB-'):continue
                        if any(k<pos<=q for pos in at):continue
                        link[i,2]=vector(k+1);link[i,4]=vector(q)
                        if q==k+3:link[i,3]=vector(k+2)
                        if not(link[i,2].any()and link[i,4].any()and(q==k+2 or link[i,3].any())):
                            link[i]=0;continue
                        p=k;kind[i]=4;break
            if p>=0:
                assert lo<=p<hi and kind[i]
                touched[i]=p;deny[i]=axis
                suppress[b+3:e]|=at[3:]==p
            if kind[i] in (2,3,5):assert link[i,0].any()
            if kind[i]==3:assert link[i,1].any()
        tick()
        post=(z['kind']==20)&(a['site']>a['site'][z['offset'][:-1][np.repeat(np.arange(m),np.diff(z['offset']))]+2])
        return dict(kind=kind,deny=deny,link=link,suppress=suppress,actor=actor,particle=phrasal,post=post),dict(trigger=touched,h=h)
    return infer
