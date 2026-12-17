"""V904. Sentence-cooccurrence sets. No WordNet hierarchy, no evaluation labels, no neural updates."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

N=Path('research/artifacts/ed_v900_dec17')
for g in ['LICENSE','SemCor_README']:shutil.copyfile(N/g,root/g)
read=lambda p:json.loads(p.read_bytes())
# No sense IDs, order ranks, glosses, fine labels or held sequences.
with np.load(N/'split.npz')as f:
    y=f['labels'];o=f['offsets'][:30895];x=f['ids'][:len(y)]
assert o[-1]==len(y)==len(x)==713890
types,t=np.unique(x,return_inverse=True);t=t.reshape(-1)
assert len(types)==33111 and min(types)>=2
tc=len(types);total=np.bincount(t)
use=np.flatnonzero(y>=0)
sup=np.zeros((tc,40),dtype=np.float32)
np.add.at(sup,(t[use],y[use]),1)
# Every observed form-sense is a point. Its context is a sum of training sentence vectors.
# Class counts for CENTER use the TRAIN label only. The sentence features use no labels.
form,meaning=np.nonzero(sup)
assert 17594<=len(form)<40000
which=np.full((tc,40),-1,dtype=int)
which[form,meaning]=np.arange(len(form))
target=which[t[use],y[use]]
rows=np.repeat(np.arange(30894),np.diff(o))
df=np.bincount(np.unique(rows.astype(np.int64)*tc+t)%tc,minlength=tc)
idf=np.log((1+len(o))/(1+df))
def unit(z):return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-6)
def sums(idx,v,n):
    ix=np.argsort(idx,kind='stable')
    first=np.flatnonzero(np.r_[True,np.diff(idx[ix])!=0])
    arr=np.zeros((n,v.shape[1]),np.float32)
    arr[idx[ix[first]]]=np.add.reduceat(v[ix],first,axis=0)
    return arr
guard()
# Fixed sparse relation to other words through random projections, no pretrained embeddings.
rng=np.random.default_rng(904)
v=unit(rng.standard_normal((tc,256),dtype=np.float32))
scale=(np.minimum(idf,7)*(df>1)*(idf>2.1)).astype('f')
v*=scale[:,None]
def contexts(seq):
    sent=np.zeros((30894,256),np.float32)
    for b in range(0,len(seq),24000):
        guard();a=slice(b,b+24000)
        sent+=sums(rows[a],v[seq[a]],len(sent))
    result=np.zeros((len(form),256),np.float32)
    for b in range(0,len(use),12000):
        guard();ii=use[b:b+12000]
        # Remove the center from the pooled sentence. Control permutes the whole stream.
        ctx=unit(sent[rows[ii]]-v[seq[ii]])
        result+=sums(target[b:b+12000],ctx,len(form))
    return unit(result)
def induce(features):
    # K=984, min per broad class where enough points. Spherical centroid assignment.
    cells=np.bincount(meaning,minlength=40)
    alloc=np.minimum(cells,3)
    for _ in range(984-int(alloc.sum())):
        alloc[np.argmax(np.where(alloc<cells,cells/(alloc+.5),0))]+=1
    assert alloc.sum()==984
    centers=[];parents=[];idx=[];weights=[];assign=[]
    rg=np.random.default_rng(904)
    sparse=np.zeros((len(form),4),np.float32)
    where=np.zeros((len(form),4),np.int16)
    for j,k in enumerate(alloc):
        if not k:continue
        group=np.flatnonzero(meaning==j)
        mat=features[group]
        ord0=rg.permutation(len(group))[:k]
        mu=mat[ord0]
        for it in range(10):
            if it%4==0:guard()
            score=mat@mu.T
            which=score.argmax(1)
            new=sums(which,mat,k)
            mu=unit(new+.02*mu)
        r=(mat@mu.T)
        sel=(-r).argsort(axis=1)[:,:4]
        s=np.take_along_axis(r,sel,axis=1)
        p=np.exp(9*(s-s.max(1,keepdims=True)))
        p/=p.sum(1,keepdims=True)
        sparse[group,:sel.shape[1]]=p
        where[group,:sel.shape[1]]=sel+len(centers)
        centers.extend(mu);parents.extend([j]*k)
    assert len(centers)==984 and np.allclose(sparse.sum(1),1)
    return np.stack(centers),np.array(parents),where,sparse
out=dict(form=form,meaning=meaning,types=types,counts=sup)
for prefix,seq in [('train',t),('shuffle',rng.permutation(t))]:
    feat=contexts(seq)
    mu,par,ix,wt=induce(feat)
    out.update({prefix+'_'+k:v for k,v in dict(feat=feat,mu=mu,par=par,ix=ix,wt=wt).items()})
    guard()
    assert np.max(ix)<984 and np.min(ix)>=0 and np.isfinite(feat).all()
with (root/'context.npz').open('xb')as f:np.savez(f,**out)
assert all(np.array_equal(v,np.load(root/'context.npz')[k])for k,v in out.items())
guard()
assert all(sha(f)==v for f,v in plan['files'].items())
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,full_shapes=True,frozen=True,CUDA_initialized=False,calls=0,updates=0,solves=0,rounds=10,arms=2,items=len(form),sha=sha(root/'context.npz'))))
print('CPU_PREFLIGHT_PASS')
