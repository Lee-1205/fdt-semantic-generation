"""V622 exploration. Pool TRAIN inflections to estimate object preferences. Apply after D only."""
from collections import Counter,defaultdict
from graph_ed_v604 import TYPES
from mood_ed_v620 import label,walk,clause_words
from quantified_ed_v618 import revise
from partitive_ed_v608 import order

class Frames:
    def __init__(self,train_blocks,check):
        self.words=defaultdict(Counter)
        self.obj=defaultdict(Counter)
        self.person=Counter()
        for j,line in enumerate(train_blocks):
            if not j%128:check()
            r={a[0]:a for s in line.splitlines() if (a:=s.split('\t'))[0].isdigit()}
            for token in r.values():
                form,base,tag=token[1].lower(),token[2].lower(),token[3]
                self.words[form,tag][base]+=1
                if token[7]!='obj' or token[6]not in r:continue
                h=r[token[6]]
                if h[3]!='VERB':continue
                pred=h[2].lower()
                self.obj[pred][base]+=1
                if tag=='PROPN' or (tag=='PRON'and base in ('i','you','he','she','they','who','someone','anyone','everyone','somebody')):
                    self.person[pred]+=1
    def lemma(self,w,k):
        vals=self.words.get((w,k))
        if vals:return vals.most_common(1)[0][0]
        if k=='NOUN'and w.endswith('ies'):return w[:-3]+'y'
        if k=='NOUN'and w.endswith('s')and not w.endswith('ss'):return w[:-1]
        return w
    def gate(self,g):
        for x in walk(g):
            top=self.lemma(x[2],'VERB')
            for z in x[3]:
                if label(z)!='ccomp':continue
                verb=self.lemma(z[2],'VERB')
                for k in z[3]:
                    if label(k)!='obj':continue
                    n=self.lemma(k[2],'NOUN')
                    if self.obj[verb][n]:continue
                    # Unknown pair. Veto when the matrix verb can take the object,
                    # or when the lower predicate often takes animate/proper objects.
                    count=sum(self.obj[verb].values())
                    if self.obj[top][n]:return 'matrix'
                    if count>=3 and self.person[verb]/count>=1/3:return 'preference'
        return ''
def local(z):
    r,p,w,c=z
    kids=[local(t)for t in c]
    if p==3 and any(label(y)=='cop' for y in kids) and not any(label(y)=='aux:pass' for y in kids):
        kids=[(TYPES.index('nsubj'),*t[1:])if label(t)=='nsubj:pass'else t for t in kids]
    return r,p,w,tuple(sorted(kids))
def adjust_late(seq,g):
    # Only reorder a contiguous auxiliary-time-adverb-verb sequence inside a unique clause.
    seq=list(seq)
    for n in walk(g):
        t=[x[2] for x in n[3] if label(x)=='advmod' and x[2] in ('late','early') and not x[3]]
        if n[1]!=6 or len(t)!=1 or seq.count(n[2])!=1:continue
        i=seq.index(n[2])
        if i>=2 and seq[i-1]==t[0] and any(label(k)=='aux'and k[2]==seq[i-2]for k in n[3]):
            seq[i],seq[i-1]=seq[i-1],seq[i]
    return seq
def repair(g,q,grammar,table,frames):
    n,edits=revise(g,table)
    stop=frames.gate(n)if edits else ''
    if stop:n,_=revise(g,{});edits={'hold':stop}
    if n and n[2] in table and any(label(k)=='ccomp'for k in n[3]):
        n=local(n)
        v=adjust_late(clause_words(n,q,grammar),n)
    else:v=clause_words(n,q,grammar)
    assert Counter(v)==Counter(x[2]for x in walk(g))
    return dict(graph=n,words=v,question=q,phrase=' '.join(v).replace(" n't","n't").replace(" '","'"),changes=edits)
