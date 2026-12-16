from pathlib import Path
import os,time,shutil,json,hashlib,collections
from ed_memory_v576 import Watch
w=Watch();w.check(True);start=time.monotonic()
def guard():
    w.check();assert time.monotonic()-start<110 and shutil.disk_usage('.').free>110*2**30
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as fp:
        for q in iter(lambda:fp.read(2**20),b''):h.update(q)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_bytes().decode('utf-8-sig'))
def a(v):return Path(f'research/artifacts/ed_v{v}_dec16')
def d(v):return Path(f'runs/ed_v{v}_dec16')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
assert __debug__
src=d(829)/'features.npz';pred=d(830)/'margin_320.npz';tr=a(828)/'training.json'
for f,pin in [(src,'03170c7bfcda162cb4d6db1412d8b5bd3b111ff5376fe80f3cbca26ce2b6a299'),(pred,'c7e77df205ed898eb597f3a414e8232a8584cec83cc5af6b3ed366222763e250'),(tr,'a880b284b386dea6a69a29fa6fb3507a37ffa8bb9ddb022a939ed2c6ddf0481a')]:
    assert sha(f)==pin
    guard()
labels=read(tr)['train']
assert len(labels)==640
with np.load(src)as f,np.load(pred)as z:
    offsets=f['offsets'][:641];N=offsets[-1]
    y=np.zeros(N,bool)
    y[offsets[:-1]+np.array([x[0]for x in labels])]=True
    assert y.sum()==640
    streams=dict(semantic=z['packet'][:N],frozen=f['packet'][:N],output=f['dcode'][:N])
    original=z['gate'][:N].astype(float)
def threshold(s):
    u=np.unique(s)
    mids=(u[:-1]+u[1:])*.5
    okp=np.searchsorted(np.sort(s[y]),mids)
    okn=np.searchsorted(np.sort(s[~y]),mids)
    j=(okn*y.sum()-okp*(~y).sum()).argmax()
    return mids[j]
def norm(x):
    x=x.astype(np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def fit(X):
    X=norm(X)
    lam,Q=np.linalg.eigh(X[y].T@X[y]/y.sum())
    V=Q[:,-10:]
    energy=np.sum((X@V)**2,1)
    return V,energy,lam[-10:].sum()
out={'logit_cut':threshold(original)}
for k,X in streams.items():
    guard()
    V,s,expl=fit(X)
    cut=threshold(s)
    assert np.isfinite(s).all()and np.allclose(s,fit(X)[1])
    out[k]=V;out[k+'_cut']=cut
    print(k,expl,cut,'fit',int((s[y]>=cut).sum()),int((s[~y]>=cut).sum()))
print('train',N,'positive',y.sum(),'logit',out['logit_cut'])
guard()
a(831).mkdir()
with (a(831)/'head.npz').open('xb')as f:np.savez(f,**out)
print(sha(a(831)/'head.npz'))
