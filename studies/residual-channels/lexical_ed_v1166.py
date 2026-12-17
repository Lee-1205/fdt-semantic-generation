"""Project the same basic and contextual addresses, with residual selection for P only.
Do not send lookup keys to D."""
import numpy as np
from pool_ed_v1139 import family
from residual_ed_v1165 import project
def lookup(lines,tags,g,index,code,B,guard):
    ids=np.array([index.get(u,-1)for u in family(lines,tags,g,guard)])
    mass=code['mass'][ids].copy();mass[ids<0]=0
    values=project(code['address'][ids],mass,B,guard)
    assert np.all((np.linalg.norm(values,axis=1)>0)==(ids>=0))
    return values
def fit_reader(X,labels,lemma,tags,rules,guard):
    from components_ed_v1096 import unit
    guard()
    joint,pair=np.unique(np.column_stack([labels,tags]),axis=0,return_inverse=True);pair=pair.reshape(-1)
    assert len(joint)==18042
    W=np.zeros((len(joint),337),'f');np.add.at(W,pair,X)
    lookup={v:i for i,v in enumerate(rules['lemmas'])}
    use=np.linalg.norm(X[:,:192],axis=1)>0
    ids=np.array([lookup.get(w.lower(),-1)for s in lemma for w,t in s])
    assert ids[use].min()>=0
    R=np.zeros((len(lookup),192),'f');np.add.at(R,ids[use],X[use,:192])
    return dict(D=unit(W),y=joint[:,0],W=unit(R))
def marker(X,y,rel,g,guard):
    from collections import Counter
    key=Counter(y[rel]);total=Counter(y)
    words=[w for w,n in key.items() if n>=8 and n/total[w]>=.65]
    bank=[]
    for w in words:
        m=(y==w)&rel
        vals=X[m,:192].mean(0);n=np.linalg.norm(vals)
        if n>.5:bank.append(vals/n)
    return np.stack(bank)
def boundaries(tags,o,g):
    # Only segment coordination with an overt clause nucleus on each side.
    # No words, gold spans or punctuation flags are read.
    cc=g['tags'].index('CC')
    finite=np.isin(tags,[g['tags'].index(x)for x in ['VBD','VBP','VBZ','MD']])
    nominal=np.isin(tags,[g['tags'].index(x)for x in ['NNP','NNPS','NN','NNS','PRP','WP','EX']])
    out=[0];parent=[]
    for i,(a,b)in enumerate(zip(o,o[1:])):
        k=a
        for t in a+np.flatnonzero(tags[a:b]==cc):
            if t-k<3 or b-t<4 or not finite[k:t].any():continue
            r=np.flatnonzero(finite[t+1:min(b,t+7)])
            if len(r) and nominal[t+1:t+1+r[0]].any():
                out.extend([t,t+1]);parent.extend([i,i]);k=t+1
        out.append(b);parent.append(i)
    assert min(np.diff(out))>0
    return np.array(out),np.array(parent)
