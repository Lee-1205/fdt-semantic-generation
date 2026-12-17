"""Choose a frozen, shared readout using only pairwise coverage in the global fuzzy prior.
The table has 523776 one-bit entries. It stores no address list per word, label, or sentence."""
import numpy as np
I,J=np.triu_indices(24,1)
def edges(p,w):
    a=p[:,I].astype('i');b=p[:,J].astype('i')
    assert (p>=0).all() and (p<1024).all()
    good=(w[:,I]>0)&(w[:,J]>0)
    assert (a[good]<b[good]).all()
    return np.where(good,b*(b-1)//2+a,-1)
def aggregate(p,w,guard):
    T=np.zeros(1024*1023//2+1,bool)
    for j in range(0,len(p),1024):
        guard();e=edges(p[j:j+1024],w[j:j+1024])
        T[e]=True
    T[-1]=True
    return T
def detect(p,w,T,guard):
    result=[]
    for j in range(0,len(p),1024):
        guard();e=edges(p[j:j+1024],w[j:j+1024])
        result.append(np.where((e<0).all(1),-1,(~T[e]).sum(1)))
    return np.concatenate(result).astype('i2')
def choose(missing,document,novel):
    return np.where(missing==0,document,novel)
