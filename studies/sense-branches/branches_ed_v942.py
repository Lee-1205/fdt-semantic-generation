"""Recover per-definition fuzzy distributions before V929 spelling pooling.
No usage examples, frequency ranks or per-sense tag counts."""
import re,zipfile,math
from collections import defaultdict,Counter
import numpy as np

def fit(file,vocab,guard):
    # The columns are discovered from the graph. Terms may occur in many groups.
    words={v:j for j,v in enumerate(vocab)}
    head=[];sense=[];terms=[];df=Counter()
    with zipfile.ZipFile(file)as z:
        for k in ('noun','verb'):
            for row in z.open('wordnet31/data.'+k):
                if row.startswith(b' '):continue
                if not len(head)%2000:guard()
                pre,gloss=row.decode('latin1').split('|',1);a=pre.split()
                h=set(v.lower()for v in a[4:4+2*int(a[3],16):2]if v.isalpha())
                if not h:continue
                g=set(re.findall('[a-z]{3,}',gloss.lower().split('"')[0].split(';')[0]))
                # WordNet data files store lex_id in hex and keys use decimal.
                sense.append(sorted([w.lower()+'%'+('1'if k=='noun'else '2')+':'+a[1]+':%02d::'%int(num,16)for w,num in zip(a[4:4+2*int(a[3],16):2],a[5:4+2*int(a[3],16):2])if w.isalpha()]))
                head.append(sorted(h));terms.append(sorted(g|h));df.update(g|h)
    # Canonical ordering prevents frequency-sorted sense precedence.
    ids=sorted(range(len(head)),key=lambda i:(head[i],terms[i]))
    head=[head[i]for i in ids];terms=[terms[i]for i in ids]
    sense=[sense[i]for i in ids]
    inv=defaultdict(list);n=len(head)
    for i,ts in enumerate(terms):
        for w in ts:
            if 2<=df[w]<=80:inv[w].append(i)
    edges=[];rand=np.random.default_rng(929)
    idf={w:math.log(n/(df[w]+1))**2 for w in inv}
    for i,ts in enumerate(terms):
        if not i%1024:guard()
        row=defaultdict(float);hh=set(head[i])
        for w in ts:
            if w not in inv:continue
            strength=idf[w]/math.sqrt(df[w])
            for j in inv[w]:
                if i==j or w in hh and w in head[j]:continue
                boost=2. if w in hh or w in head[j]else 1.
                row[j]+=strength*boost
        # No edges for shared spelling alone. Keep all reliable edges.
        edges.append([(j,b)for j,b in row.items()if b>=9])
    del inv
    labs=list(range(n));degree=np.array([sum(w for j,w in e)for e in edges])
    den=np.maximum(degree,1.)**.5
    for turn in range(10):
        diff=0
        for t,i in enumerate(rand.permutation(n).tolist()):
            if t%5000==0:guard()
            e=edges[i]
            if not e:continue
            vote=defaultdict(float)
            for j,b in e:vote[labs[j]]+=b/den[j]
            a=max(vote,key=vote.get)
            if vote[a]>vote.get(labs[i],0)+1.e-8:labs[i]=a;diff+=1
        if not diff:break
    counts=Counter(labs)
    addr={k:i for i,k in enumerate(sorted(k for k,v in counts.items()if v>=2))}
    keys=defaultdict(set);per_word=defaultdict(list)
    col=[];val=[];off=[0];tokens=[];starts=[0];freq=Counter()
    for i,e in enumerate(edges):
        if not i%2048:guard()
        vote=Counter()
        for j,b in e:
            if labs[j]in addr:vote[addr[labs[j]]]+=b/den[j]
        if vote:
            total=sum(vote.values())
            if labs[i]in addr:vote[addr[labs[i]]]+=total
            total=sum(vote.values())
            for j,w in sorted(vote.items()):col.append(j);val.append(w/total)
        off.append(len(col))
        k=[words[w]for w in terms[i]if w in words and df[w]>=1]
        tokens.extend(k);starts.append(len(tokens));freq.update(k)
        for w in head[i]:
            if w in words:per_word[words[w]].append(i)
        for key in sense[i]:keys[key].add(i)
    counts=np.array([freq[j] for j in range(len(vocab))],'f')
    idf=np.maximum(0.,np.log((n+1)/(counts+1))-1.)
    idf[counts==0]=0
    return dict(group=np.array(col,'i'),mass=np.array(val,'f'),offset=np.array(off,'i'),word=np.array(tokens,'i'),
                start=np.array(starts,'i'),idf=idf),per_word,keys
