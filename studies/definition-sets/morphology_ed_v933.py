"""English inflection backoff to learned fuzzy priors. Multiple legal
bases allowed, original address preserved on the main encoder side."""
import numpy as np
import zipfile,collections
from definition_ed_v929 import member
def build(z,vocab,archive,guard):
    vocab_id={w:i for i,w in enumerate(vocab)}
    V=len(vocab)
    keys=collections.defaultdict(set);exc=collections.defaultdict(set)
    with zipfile.ZipFile(archive)as f:
        for pos in ('noun','verb'):
            for r in f.open('wordnet31/'+pos+'.exc'):
                key,*words=r.decode('latin1').lower().split()
                exc[key].update(words)
            for r in f.open('wordnet31/index.'+pos):
                if r.startswith(b' '):continue
                a=r.split()[0].decode('latin1')
                if a.isalpha()and a in vocab_id:keys[a].add(pos)
    rules={'noun':[('s',''),('ses','s'),('ies','y'),('men','man'),('xes','x'),('ches','ch'),('shes','sh'),('zes','z')],
           'verb':[('s',''),('es',''),('ies','y'),('ed',''),('ed','e'),('ing',''),('ing','e'),('ied','y')]}
    def proposals(w):
        if not w.isalpha() or len(w)<2:return []
        if w in exc:return sorted(exc[w])
        ans=set()
        for pos in rules:
            for suffix,add in rules[pos]:
                if not w.endswith(suffix):continue
                q=w[:-len(suffix)]+add
                if pos in keys.get(q,()):ans.add(q)
                if suffix in ('ed','ing')and not add and len(q)>3 and q[-1]==q[-2] and pos in keys.get(q[:-1],()):ans.add(q[:-1])
        return sorted(ans)
    n=np.diff(z['offset'])
    ix=[];mass=[];offset=[0];sources=[]
    for j,w in enumerate(vocab):
        if j%4000==0:guard()
        p=sorted({vocab_id[u]for u in proposals(w) if u in vocab_id and n[vocab_id[u]]>0 and u!=w}) if n[j]==0 else []
        if not p:
            i,h=z['offset'][j:j+2];ix.extend(z['id'][i:h]);mass.extend(z['mass'][i:h])
        else:
            group=collections.Counter()
            for t in p:
                sources.append((j,t))
                for k,v in member(z,t).items():group[k]+=v/len(p)
            ix.extend(group.keys());mass.extend(group.values())
        offset.append(len(ix))
    return dict(offset=np.array(offset,'i'),id=np.array(ix,'i'),mass=np.array(mass,'f'),size=z['size'],
                inherited=np.array(sources,'i'))
