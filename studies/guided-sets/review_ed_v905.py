"""V905. Independent scoring only after frozen predictions. No model or optimizer calls."""
import os,time,hashlib,shutil,json,sys,itertools,collections
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
from ed_memory_v576 import Watch
w=Watch();w.check(True);start=time.monotonic()
import numpy as np
def read(f):return json.loads(f.read_bytes().decode('utf-8-sig'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30
N=Path('research/artifacts/ed_v900_dec17')
z=np.load(N/'split.npz')
ix=z['ix'];wt=z['weight'];parent=z['parent']
J=Path('research/artifacts/ed_v904_dec17')
assert read(J/'cpu_preflight_owned/final_status.json')['exit']['all_owned_processes_gone']
assert sha(J/'context.npz')=='31ab9eabac64f9064d5e826254aa2ef639e5c87e3b0708ed873940762105e77d'
assert sha(N/'keys.json')=='92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad'
assert sha(N/'split.npz')=='407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23'
keys=read(N/'keys.json');vocab=keys['vocab']
a=dict(np.load(J/'context.npz'))
fo=a['types'];layout=ix[fo];mass=wt[fo]
form,meaning=a['form'],a['meaning']
ids=z['ids'];y=z['labels']
counts=np.bincount(ids[:len(y)],minlength=len(vocab))[fo]
def normalize(a):return a/np.linalg.norm(a,axis=1,keepdims=True).clip(1.e-9)
trained=a['counts'].sum(1)
assert trained.sum()==138019
features={}
co=parent[layout[:,0]]
index=np.full(len(fo),-1,dtype=int)
agree=co[form]==meaning
index[form[agree]]=np.flatnonzero(agree)
# For evaluation choose only forms with unambiguous agreement on the broad category.
trained=np.where((index>=0)&(a['counts'].argmax(1)==co),trained,0)
for arm in ['train','shuffle']:
    features[arm+'_context']=normalize(a[arm+'_feat'][index])
    mu=a[arm+'_mu'];route=a[arm+'_ix'];wgt=a[arm+'_wt']
    dense=np.zeros((len(form),984),np.float32)
    np.add.at(dense,(np.arange(len(form))[:,None],route),wgt)
    assert np.allclose(dense.sum(1),1.)
    features[arm+'_membership']=normalize(dense[index])
    features[arm+'_centroid']=normalize((dense@mu)[index])
    guard()
rng=np.random.default_rng(903)
def triplets(min_count):
    valid=(mass[:,0]>.999)&(layout[:,0]>=40)&(counts>=min_count)&(trained>0)
    good=np.flatnonzero(valid)
    word=np.array([vocab[i]for i in fo])
    group=layout[:,0];co=parent[group]
    freq=np.floor(np.log2(counts))
    triples=[]
    for j in good:
        def different(a,b):
            return a[:3]!=b[:3]and a not in b and b not in a
        pos=good[group[j]==group[good]]
        pos=[k for k in pos if different(word[j],word[k])]
        if not pos:continue
        neq=good[(co[good]==co[j])&(group[good]!=group[j])]
        for k in pos:
            neg=neq[freq[neq]==freq[k]]
            neg=[v for v in neg if different(word[j],word[v])and different(word[k],word[v])]
            if neg:
                for v in rng.choice(neg,size=min(10,len(neg)),replace=False):triples.append((j,k,v))
    i,j,k=np.array(triples).T;unq,bin0=np.unique(i,return_inverse=True)
    guard()
    out=dict(words=len(unq),clusters=len(set(group[unq].tolist())),comparisons=len(i))
    rows={}
    for name,b in features.items():
        guard()
        better=np.concatenate([(b[ii]*(b[j[n:n+1024]]-b[k[n:n+1024]])).sum(1) for n in range(0,len(i),1024)for ii in [i[n:n+1024]]])
        ratios=np.bincount(bin0,weights=(better>1e-7)+.5*(abs(better)<=1e-7))/np.bincount(bin0)
        rows[name]=ratios
        groups,nums=np.unique(group[unq],return_inverse=True)
        ct=np.bincount(nums);values=np.bincount(nums,weights=ratios)
        resample=np.random.default_rng(903).integers(len(groups),size=(3000,len(groups)))
        boots=values[resample].sum(1)/ct[resample].sum(1)
        out[name]=[float(np.mean(ratios)),np.quantile(boots,[.025,.975]).tolist()]
    for key in ['context','membership','centroid']:
        delta=rows['train_'+key]-rows['shuffle_'+key]
        values=np.bincount(nums,weights=delta)
        boots=values[resample].sum(1)/ct[resample].sum(1)
        out['paired_'+key]=[float(np.mean(delta)),np.quantile(boots,[.025,.975]).tolist()]
    return out
sub={str(k):triplets(k)for k in [1,3,10]}
guard()
print(sub)
par=a['train_par']
route=a['train_ix'];wgt=a['train_wt'];feat=a['train_feat'];mu=a['train_mu']
sets=[]
for j in range(984):
    inds=np.flatnonzero(route[:,0]==j)
    assert all(meaning[inds]==par[j])
    scores=feat[inds]@mu[j]
    rank=inds[np.argsort(-scores,kind='stable')]
    sets.append(dict(id=j+40,broad=keys['classes'][par[j]],n=len(rank),samples=[[vocab[fo[form[k]]],float(wgt[k,0]),int(a['counts'][form[k],meaning[k]])] for k in rank[:16]]))
sizes=[e['n']for e in sets]
print(sum(t>0 for t in sizes),sum(t>=3 for t in sizes),sum(t>=10 for t in sizes))
guard()
if sys.argv[1:]==['save']:
    E=Path('../outputs/FDT_GUIDED_SETS_20261217_evidence')
    for f,v in [('context_sets',sets),('context_tests',sub)]:
        with (E/(f+'.json')).open('x')as fd:json.dump(v,fd,indent=1)
