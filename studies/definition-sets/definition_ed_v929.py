"""Induce overlapping groups by shared definitional evidence. Discard all
example sentences, sense frequencies, taxonomy pointers and sense numbers."""
import re,zipfile,math
from collections import defaultdict,Counter
import numpy as np

def fit(file,vocab,guard):
    # The columns are discovered from the graph. Terms may occur in many groups.
    words={v:j for j,v in enumerate(vocab)}
    head=[];terms=[];df=Counter()
    with zipfile.ZipFile(file)as z:
        for k in ('noun','verb'):
            for row in z.open('wordnet31/data.'+k):
                if row.startswith(b' '):continue
                if not len(head)%2000:guard()
                pre,gloss=row.decode('latin1').split('|',1);a=pre.split()
                h=set(v.lower()for v in a[4:4+2*int(a[3],16):2]if v.isalpha())
                if not h:continue
                g=set(re.findall('[a-z]{3,}',gloss.lower().split('"')[0].split(';')[0]))
                head.append(sorted(h));terms.append(sorted(g|h));df.update(g|h)
    # Canonical ordering prevents frequency-sorted sense precedence.
    ids=sorted(range(len(head)),key=lambda i:(head[i],terms[i]))
    head=[head[i]for i in ids];terms=[terms[i]for i in ids]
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
    del inv,terms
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
    group=defaultdict(Counter)
    for i,e in enumerate(edges):
        if not i%2048:guard()
        vote=Counter()
        for j,b in e:
            if labs[j]in addr:vote[addr[labs[j]]]+=b/den[j]
        if not vote:continue
        z=sum(vote.values())
        if labs[i]in addr:vote[addr[labs[i]]]+=z
        z=sum(vote.values())
        for w in head[i]:
            if w not in words:continue
            q=group[words[w]]
            for h,v in vote.items():q[h]+=v/z
    ix=[];mass=[];offset=[0]
    for j in range(len(vocab)):
        if j in group:
            z=sum(group[j].values())
            for k,v in sorted(group[j].items()):ix.append(k);mass.append(v/z)
        offset.append(len(ix))
    return dict(offset=np.array(offset,'i'),id=np.array(ix,'i'),mass=np.array(mass,'f'),
                size=np.array([counts[k]for k in addr],'i'),passes=turn+1,entries=n)

def member(z,i):
    l,h=z['offset'][i:i+2]
    return dict(zip(z['id'][l:h].tolist(),z['mass'][l:h].tolist()))

def gram(z,seed):
    # Project the cues learned from TRAIN to every member via the same affinity.
    B=np.zeros((len(z['size']),len(seed)),'f')
    for a,group in enumerate(seed):
        for i in group:
            for k,v in member(z,i).items():B[k,a]+=v/len(group)
    A=np.zeros((len(z['offset'])-1,len(seed)),'f')
    np.add.at(A,np.repeat(np.arange(len(A)),np.diff(z['offset'])),B[z['id']]*z['mass'][:,None])
    return A,B
