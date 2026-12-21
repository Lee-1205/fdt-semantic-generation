"""Learned distributed word form, local to a nominal role.
No input string, word index, length, character labels or reference set in the packet.
The code expresses form. Entity resolution must be tested separately.
"""
import numpy as np
WIDTH=16
RANK=12
def allowed(w):
    return w.isascii() and w.isalpha() and w.islower() and 3<=len(w)<WIDTH

def sequences(words):
    ids=np.full((len(words),WIDTH),-1,'i')
    for j,w in enumerate(words):
        assert allowed(w)
        ids[j,:len(w)]=np.frombuffer(w.encode('ascii'),'u1')-97
        ids[j,len(w)]=26
    return ids

def unit(X):
    return X/np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1.e-12)

def fit(words,tick):
    # Character neighbourhoods including a separate outside symbol.
    seq=sequences(words)
    u=np.pad(np.where(seq<0,27,seq),((0,0),(2,2)),constant_values=27)
    valid=seq>=0
    blocks=[]
    for d in [-2,-1,1,2]:
        tick()
        t=u[:,2+d:2+d+WIDTH]
        a=np.bincount(28*seq[valid]+t[valid],minlength=27*28).reshape(27,28)
        blocks.append(np.sqrt((a+.5)/(a.sum(1,keepdims=True)+14)))
    data=np.column_stack(blocks)
    # Balanced, centred character features and a learned dense positional basis.
    tick(solve=1)
    L,S,_=np.linalg.svd(data-data.mean(0),full_matrices=False)
    code=unit(L[:,:RANK])
    raw=embed(seq,code)
    flat=raw.reshape(len(seq),-1)
    tick(solve=1)
    eig,rotation=np.linalg.eigh(flat.T@flat/len(flat))
    # The last position has EOS only, so its sample covariance is singular.
    # Retain a full orthonormal basis, including the nullspace. No whitening.
    assert eig[0]>-1e-9 and np.allclose(rotation.T@rotation,np.eye(192),atol=1e-9)
    # Class-balanced shared ridge discriminant, including EOS.
    X=raw[valid];y=seq[valid]
    weights=1/np.bincount(y)[y]
    tick(solve=1)
    WT=X.T*weights
    out=np.linalg.solve(WT@X+.01*np.eye(RANK),WT@np.eye(27)[y])
    out=unit(out.T).T
    score=code@out
    assert (score.argmax(1)==np.arange(27)).all()
    margins=np.diff(np.sort(score,axis=1)[:,-2:]).ravel()
    return (dict(code=code.astype('f'),mix=rotation.astype('f')),
            dict(unmix=rotation.T.astype('f'),head=out.astype('f')),
            dict(training=len(words),min_margin=float(margins.min()),supported_rank=int((eig>1.e-8).sum()),orthogonal_error=float(abs(rotation.T@rotation-np.eye(192)).max()),
                 rank=RANK,width=WIDTH,fit_characters=int(valid.sum()),min_support=int(np.bincount(y).min())))
def embed(seq,code):
    return np.where((seq>=0)[:,:,None],code[seq],0.)
def encode(words,enc):
    h=embed(sequences(words),enc['code'])
    return unit(h.reshape(len(words),192)@enc['mix']).astype('f2').astype('f')

def decode(X,dec):
    assert X.ndim==2 and X.shape[1]==192
    assert np.isfinite(X).all()
    h=(X@dec['unmix']).reshape(len(X),WIDTH,RANK)
    score=unit(h)@dec['head']
    confidence=np.diff(np.sort(score,axis=-1)[:,:,-2:],axis=2)[:,:,0]
    y=score.argmax(2);power=np.linalg.norm(h,axis=2)
    out=[]
    for a,b,c in zip(y,confidence,power):
        stop=np.flatnonzero((a==26)&(c>.12))
        if len(stop)!=1:
            out.append(None);continue
        end=int(stop[0]);s=slice(None,end+1)
        if (end<3 or (b[s]<.035).any() or (c[s]<.12).any()
                or (c[end+1:]>.12).any() or (a[:end]>=26).any()):
            out.append(None);continue
        out.append(''.join(chr(int(k)+97) for k in a[:end]))
    return out
