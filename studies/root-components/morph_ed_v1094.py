"""Surface realization is separate from lemma membership. No sense tags or usage examples."""
from collections import Counter,defaultdict
import numpy as np
import zipfile

TARGET=('VB','VBP','VBZ','VBD','VBN','VBG','NN','NNS')
def family(tag):return 'v' if tag in TARGET[:6] else 'n' if tag in TARGET[6:] else '-'
def valid(w):return w.isascii() and w.isalpha()
def build(words,tags,archive,guard):
    forms=defaultdict(Counter);irregular=defaultdict(set);lex=defaultdict(set)
    with zipfile.ZipFile(archive)as z:
        for key,pos in [('verb','v'),('noun','n')]:
            for ln in z.open('wordnet31/index.'+key):
                if ln.startswith(b' '):continue
                w=ln.split()[0].decode('latin1')
                if valid(w):lex[w].add(pos)
            for ln in z.open('wordnet31/'+key+'.exc'):
                w,*roots=ln.decode('latin1').lower().split()
                for r in roots:
                    if valid(r):irregular[w,pos].add(r)
    labels=sorted({t for s in tags for _,t in s})
    ix={t:i for i,t in enumerate(labels)}
    K=len(ix);trans=np.full((K+1,K+1),.12)
    lexcount=defaultdict(lambda:np.zeros(K))
    suffix=defaultdict(lambda:np.zeros(K))
    for i,(sent,lab) in enumerate(zip(words,tags,strict=True)):
        if i%500==0:guard()
        last=K
        for w,(r,t)in zip(sent,lab,strict=True):
            w=w.lower();c=ix[t]
            trans[last,c]+=1;last=c
            lexcount[w][c]+=1
            if valid(w) and valid(r) and t in TARGET:
                forms[w,t][r]+=1;lex[r].add(family(t))
            for n in range(1,min(4,len(w))+1):suffix[w[-n:]][c]+=1
        trans[last,K]+=1
    prior=trans[:,:K].sum(0);prior/=prior.sum()
    trans=np.log(trans/trans.sum(1,keepdims=True))
    model=dict(tags=labels,trans=trans.tolist(),prior=prior.tolist(),
        endings={w:c.tolist()for w,c in suffix.items()if c.sum()>=3},
        seen={w:c.tolist()for w,c in lexcount.items()},
        known={w:sorted(s)for w,s in lex.items()},
        irregular={w+'|'+p:sorted(s)for (w,p),s in irregular.items()},
        forms={w+'|'+t:c.most_common(1)[0][0]for (w,t),c in forms.items()})
    return model

def propose(w,t,m):
    w=w.lower();p=family(t)
    if p=='-' or not valid(w):return w
    seen=m['forms'].get(w+'|'+t)
    if seen:return seen
    if t in ('VB','VBP','NN'):return w
    irregular=m['irregular'].get(w+'|'+p,[])
    if irregular:return irregular[0]
    choices=[]
    if t in ('VBZ','NNS') and w.endswith('s'):
        if w.endswith('ies'):choices.append(w[:-3]+'y')
        choices.append(w[:-1])
        if w.endswith('es'):choices.append(w[:-2])
    if (t in ('VBD','VBN') and w.endswith('ed')) or (t=='VBG' and w.endswith('ing')):
        b=w[:-3]if t=='VBG'else w[:-2]
        if w.endswith('ied'):choices.append(b[:-1]+'y')
        if len(b)>2 and b[-1]==b[-2]:choices.append(b[:-1])
        choices.extend([b,b+'e'])
    choices=[r for r in choices if len(r)>=2]
    for r in choices:
        if p in m['known'].get(r,[]):return r
    if p in m['known'].get(w,[]):return w
    return choices[0]if choices else w

class Analyzer:
    def __init__(self,m):
        self.m=m;self.tags=m['tags'];self.T=np.array(m['trans']);self.pr=np.array(m['prior'])
        self.cache={}
    def emissions(self,form):
        if form in self.cache:return self.cache[form]
        w=form.lower();q=self.pr
        for i in range(1,min(len(w),4)+1):
            if w[-i:] in self.m['endings']:
                c=np.array(self.m['endings'][w[-i:]])
                q=(c+8*q)/(c.sum()+8)
        lex=self.m['seen'].get(w)
        if lex:
            c=np.array(lex)
            q=(c+.5*q)/(c.sum()+.5)
        elif form.istitle():
            q=q.copy();q[self.tags.index('NNP')]+=.7
        v=np.log(q+1.e-8)-np.log(self.pr)
        self.cache[form]=v
        return v
    def parse(self,sent,context=True):
        v=self.T[-1,:-1]
        trace=[]
        for i,w in enumerate(sent):
            if i:
                a=v[:,None]+self.T[:-1,:-1];trace.append(a.argmax(0));v=a.max(0)
            v=v+self.emissions(w)
        best=[int((v+self.T[:-1,-1]).argmax())]
        for back in trace[::-1]:best.append(int(back[best[-1]]))
        labels=best[::-1] if context else [(self.emissions(w)+np.log(self.pr)).argmax() for w in sent]
        return [(propose(w,self.tags[t],self.m),self.tags[t]) for w,t in zip(sent,labels)]
