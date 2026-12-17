"""A second readout from P. The output vectors are from an earlier distributional model.
No lookup of the input spelling or optimization on development predictions."""
import numpy as np
from components_ed_v1096 import unit
from spelling_ed_v1120 import spelling
def candidates(pack,distrib,guard):
    p=pack[:,:192];g=pack[:,192:241].argmax(1)
    val,rev=np.unique(p,return_inverse=True,axis=0);rev=rev.reshape(-1)
    pieces=[]
    for j in range(0,len(val),192):
        guard()
        s=unit(val[j:j+192]@distrib['R'])@distrib['W'].T
        sel=s.argmax(1);top=s[np.arange(len(s)),sel]
        s[np.arange(len(s)),sel]=-1;gap=top-s.max(1)
        pieces.append(np.column_stack([distrib['word'][sel],top,gap]))
    idx,peak,gap=np.concatenate(pieces)[rev].T
    return idx.astype(int),peak,gap,g
def extend(base,pack,dist,vocab,rules,threshold,guard):
    idx,peak,gap,g=candidates(pack,dist,guard)
    res=list(base);open_=list(base)
    for j,(w,t) in enumerate(zip(idx,g)):
        if base[j]is not None or peak[j]<=0 or gap[j]<=0:continue
        lemma=vocab[w]
        if not lemma.isalpha():continue
        word=spelling(lemma,int(t),rules[1]) if t in (26,39,40,41,43)else lemma
        open_[j]=word
        if gap[j]>=threshold:res[j]=word
    return res,open_,peak,gap
