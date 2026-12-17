"""V903. Independent scoring only after frozen predictions. No model or optimizer calls."""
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
A=Path('research/artifacts/ed_v881_dec16')
B=Path('research/artifacts/ed_v884_dec16')
D=Path('runs/ed_v901_dec17')
N=Path('research/artifacts/ed_v900_dec17')
assert sha(D/'result.json')=='a08119a81325e28f63ee005ea1efd654e93c2237ef56024394e03d394fe69dea'
r=read(D/'result.json');nt=read(D/'root_terminal_native.json');st=read(D/'final_status.json')
assert st['exit']['all_owned_processes_gone']and nt['ownerExit']==0 and len(nt['seen'])==4 and not nt['remaining']and st['exit_code']==0 and st['status']=='COMPLETE'
assert sha(D/'plan.json')==r['plan_SHA']==nt['sha']
assert r['calls']==dict(train=4616,infer=500,probe=0,control=0)and r['initial'][0]==r['initial'][1]
for f,v in r['exports'].items():guard();assert sha(D/f)==v
assert sha(N/'split.npz')=='407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23'
assert sha(N/'scoring.json')=='9e9a3754e86756d3585446983f0a60358db9fa417ead363c87311c58f73b6361'
assert sha(N/'keys.json')=='92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad'
assert sha(A/'scoring.json')=='a64e44e485f787adda7a4b8ec3a136ba7f8992840f93fec023948956eccd1158'
data=read(A/'scoring.json')
R=data['rows'];C=data['classes'];T=R[:2006]
seen=set(l for x in T for u,v,q,l,y in x['hits'])
def panel(lo,hi):
    occ=[(i,u,v,l,y,x['doc'],tuple(x['ids'][u:v+1]))for i,x in enumerate(R[lo:hi],lo)for u,v,q,l,y in x['hits']]
    labels=np.array([C.index(q[4])if q[4]in C else -1 for q in occ])
    fresh=np.array([i for i,t in enumerate(occ)if t[3]not in seen and (t[4].startswith('n.') or lo==2936)])
    groups=collections.defaultdict(list);pairs=[]
    for i,t in enumerate(occ):groups[t[6],t[4][0]].append(i)
    for ids in groups.values():
        for i,j in itertools.combinations(ids,2):
            if occ[i][5]!=occ[j][5]and occ[i][4]!=occ[j][4]:pairs.append((i,j));break
    first={}
    for i in fresh:
        if len(occ[i][6])==1:first.setdefault(occ[i][3],int(i))
    return occ,labels,fresh,np.array(pairs,dtype=int).reshape(-1,2),np.array(list(first.values()),dtype=int)
def geom(z,panel):
    ids=panel[4];h=panel[0];x=z[ids].astype(float)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    labels=np.array([h[i][4]for i in ids]);doc=np.array([h[i][5]for i in ids])
    sim=x@x.T
    vals=[]
    for j,s in enumerate(sim):
        pos=s[(labels==labels[j])&(doc!=doc[j])]
        neg=s[(labels!=labels[j])&(doc!=doc[j])]
        if len(pos)and len(neg):
            vals.append(float((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()))
    return dict(unique=len(ids),n=len(vals),auc=float(np.mean(vals)))
def describe(x,z,pan):
    occ,y,n,p,_=pan
    pred=x.argmax(1);ok=pred==y
    assert ok.shape==y.shape and min(y)>=0
    first,second=p.T
    d=x[first,y[first]]-x[first,y[second]]+x[second,y[second]]-x[second,y[first]]
    joint=ok[p].all(1)
    g=geom(z,pan)
    return dict(total=len(y),correct=int(ok.sum()),new=len(n),novel=int(ok[n].sum()),
        pairs=len(p),both=int(joint.sum()),same=int((pred[first]==pred[second]).sum()),
        direction=int((d>1e-5).sum()),ties=int((abs(d)<=1e-5).sum()),geometry=g,
        selection=float((ok.mean()+ok[n].mean()+joint.mean()+g['auc'])/4))
inner=panel(2006,2436)
assert len(inner[0])==1645 and len(inner[2])==192
web=panel(2436,2872)
gum=panel(2936,3341)
target=panel(2872,2936)
W=slice(1645,2763);Q=slice(2763,2827);G=slice(2827,None)
assert len(web[0])==1118 and len(web[2])==142 and len(web[3])==47 and len(gum[0])==586
t=web[0];names=[x[3]for x in target[0][::4]]
assert len(names)==16
assert all(len(set(e[-1] for e in target[0][j:j+4]))==1 for j in range(0,64,4))
def intervention(x):
    q=x[Q].reshape(16,2,2,40);y=target[1].reshape(16,2,2)
    pred=q.argmax(-1);ok=(pred==y)
    delta=(np.take_along_axis(q,y[:,:,:,None],-1)-np.take_along_axis(q,y[:,:,::-1,None],-1)).sum((2,3))
    return dict(correct=int(ok.sum()),near=int(ok[:,0].all(1).sum()),far=int(ok[:,1].all(1).sum()),
                both=int(ok.all((1,2)).sum()),near_direction=int((delta[:,0]>1.e-5).sum()),
                far_direction=int((delta[:,1]>1.e-5).sum()),near_flip=int((pred[:,0,0]!=pred[:,0,1]).sum()),
                far_flip=int((pred[:,1,0]!=pred[:,1,1]).sum()),invariant=int((pred[:,0]==pred[:,1]).sum()))
guard()
z=np.load(N/'split.npz')
keys=read(N/'keys.json');vocab=keys['vocab']
assert C==keys['classes']
meta=read(N/'scoring.json')
o=z['offsets'];ids=z['ids'];y=z['labels']
base=30894
offsets=o[base:]-o[base]
rev=meta['web']
sel=read(A/'select.json')
take=np.array([offsets[i-2006]+rev[i-2006][j]for i,j in sel])
test=meta['test']
sc=[(offsets[i+1335]+j,c,doc,t[j])for i,(t,pairs,doc,si)in enumerate(test)for j,c in pairs]
sp,sy,doc=np.array([t[:3]for t in sc]).T
assert len(sy)==28375 and len(take)==3413
forms=np.array([t[-1]for t in sc])
def pairs():
    g=collections.defaultdict(list);pairs=[]
    for j,(wrd,l)in enumerate(zip(forms,sy)):g[wrd,C[l][0]].append(j)
    for a in g.values():
        for i,j in itertools.combinations(a,2):
            if doc[i]!=doc[j]and sy[i]!=sy[j]:pairs.append([i,j]);break
    return np.array(pairs)
pair=pairs()
def prob(x):
    q=np.exp(x-x.max(1,keepdims=True))
    return q/q.sum(1,keepdims=True)
scored={};pred={};posterior={}
ix=z['ix'];wt=z['weight'];parent=z['parent']
trainmask=np.bincount(ids[:len(y)],minlength=len(vocab))>0
tagmask=np.bincount(ids[:len(y)][y>=0],minlength=len(vocab))>0
def real(k):return ids[len(y):][k]
def statuses(w):
    return dict(no_train_form=~trainmask[w],no_train_tag=~tagmask[w],seeded=wt[w,0]>0,unseen_seeded=(wt[w,0]>0)&~trainmask[w],unseen_unseeded=(wt[w,0]==0)&~trainmask[w])
def count(x):return int(np.sum(x))
def split(ok,mask):return [count(ok&mask),count(mask)]
def measure(name,q):
    guard()
    webx=q[take];scx=q[sp]
    a=describe(webx[W],webx[W],web);del a['selection']
    a.update(gum=geom(webx[G],gum),stim=intervention(webx),inner=describe(webx[:1645],webx[:1645],inner))
    ok=webx[W].argmax(-1)==web[1];fresh=np.zeros(len(ok),bool);fresh[web[2]]=True
    a['newgroups']={k:split(ok,fresh&m)for k,m in statuses(real(take[W])).items()}
    ss=scx.argmax(-1);hit=ss==sy
    a['sc']=dict(n=len(ss),correct=count(hit),pairs=len(pair),joint=count(hit[pair].all(-1)),flip=count(ss[pair[:,0]]!=ss[pair[:,1]]),
        groups={k:split(hit,m)for k,m in statuses(real(sp)).items()})
    print(name,'web',a['correct'],a['novel'],a['both'],round(a['geometry']['auc'],4),round(a['gum']['auc'],4),'sc',count(hit),len(pair),a['sc']['joint'],'stim',a['stim']['correct'],a['stim']['near'],a['stim']['far'])
    scored[name]=a
    pred[name]={'web':webx[W].argmax(-1),'stim':webx[Q].argmax(-1),'sc':ss}
    posterior[name]=webx
for arm in ('seed','plain'):
    with np.load(D/(arm+'.npz'))as data0:
        for mode in data0.files:
            if mode=='fine':continue
            x=data0[mode]
            assert x.shape==(177907,40)and np.isfinite(x).all()
            measure(arm+'_'+mode,prob(x))
prev=Path('../outputs/FDT_TRANSFER_CONTRAST_20261216_evidence/decisions.json')
assert sha(prev)=='8fd58864bb0ec4198a8b3186cdfd8a20ad4a15bd584e6b39178ed533475990e3'
back=read(prev)
assert np.array_equal(back['truth'],web[1])
pred['backoff']=dict(web=np.array(back['arms']['backoff']['web']))
print('base',count(pred['backoff']['web']==web[1]))
print(scored['seed_normal']['newgroups'],scored['seed_normal']['sc'])

J=Path('research/artifacts/ed_v902_dec17_b')
assert sha(J/'memory.npz')=='af3421581bd3f751518ab244b67cc93d1c91d10865de8b2456bf7dc57a2c2914'
assert sha(J/'sets.json')=='209b2966104145e2844cf851aad0d05aa1bca79f0b939d22704019aad1cb67df'
assert read(J/'cpu_preflight_owned/final_status.json')['exit']['all_owned_processes_gone']
h=np.load(J/'memory.npz')
for m0 in ['no_detail','no_style']:measure(m0,prob(h[m0]))

guard()
# Paired document bootstrap. No independent-token assumptions.
def diff(a,b,d):
    groups,k=np.unique(d,return_inverse=True)
    k=k.flatten();n=np.bincount(k)
    delta=a.astype(int)-b.astype(int)
    v=np.bincount(k,weights=delta)
    rng=np.random.default_rng(903)
    idx=rng.integers(len(n),size=(4000,len(n)))
    stats=v[idx].sum(1)/n[idx].sum(1)
    return dict(n=len(a),docs=len(n),gain=count(delta==1),loss=count(delta==-1),pp=round(100*delta.mean(),3),interval=np.round(100*np.quantile(stats,[.025,.975]),3).tolist())
delta={}
for k in pred:
    if k=='seed_normal':continue
    val={}
    for corpus,ids0 in [('web',np.arange(len(t))),('new',web[2]),('sc',np.arange(len(sy)))]:
        tag='sc'if corpus=='sc'else 'web'
        if tag not in pred[k]:continue
        docs=doc if tag=='sc'else np.array([z[5]for z in t])
        truth=sy if tag=='sc'else web[1]
        val[corpus]=diff((pred['seed_normal'][tag]==truth)[ids0],(pred[k][tag]==truth)[ids0],docs[ids0])
    delta[k]=val
# Independently measure fine neighborhoods of the plain model. Same broad class
# and frequency bin across each comparison; exclude close morphological relatives.
import torch
torch.set_num_threads(2)
fo=h['form'];layout=ix[fo];mass=wt[fo]
counts=np.bincount(ids[:len(y)],minlength=len(vocab))[fo]
assert np.array_equal(fo,np.unique(ids[:len(y)]))
trained=np.bincount(ids[:len(y)][y>=0],minlength=len(vocab))[fo]
def normalize(a):
    return a/np.linalg.norm(a,axis=1,keepdims=True).clip(1.e-9)
features={}
for a in ['seed','plain']:
    guard()
    ck=torch.load(D/(a+'_2308.pt'),map_location='cpu',weights_only=True)
    rel=ck['model']['res'].numpy()[1:];style=ck['model']['style.weight'].numpy()[1:]
    if a=='seed':
        seed=np.zeros_like(rel)
        np.add.at(seed,(np.arange(len(fo))[:,None],parent[layout]),mass)
        rel=rel+np.log1p(seed*36)
        assert np.max(abs(prob(rel)-h['root']))<1.e-5
    features[a+'_prior']=normalize(prob(rel));features[a+'_style']=normalize(style)
rng=np.random.default_rng(903)
features['random']=normalize(rng.normal(size=(len(fo),32)))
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
    out=dict(words=len(unq),clusters=len(set(group[unq].tolist())),comparisons=len(i))
    for name,b in features.items():
        better=((b[i]*(b[j]-b[k])).sum(1))
        ratios=np.bincount(bin0,weights=(better>1e-7)+.5*(abs(better)<=1e-7))/np.bincount(bin0)
        groups,nums=np.unique(group[unq],return_inverse=True)
        ct=np.bincount(nums);values=np.bincount(nums,weights=ratios)
        resample=np.random.default_rng(903).integers(len(groups),size=(3000,len(groups)))
        boots=values[resample].sum(1)/ct[resample].sum(1)
        out[name]=[float(np.mean(ratios)),np.quantile(boots,[.025,.975]).tolist()]
    return out
sub={str(k):triplets(k)for k in [1,3]}
guard()
g=read(J/'sets.json')
detail=np.array([r0['nonzero']for r0 in g[40:]])
act=dict(form=len(fo),half=sum(e['above_half']for e in g[:40]),fine=count(detail>0),at_least_3=count(detail>=3),unlabeled=count(trained==0),high_without_tag=count((trained==0)&(h['root'].max(1)>.5)))
# Reconstruct entire sparse 1024-dimensional distribution on held positions.
def sparse1024():
    p=posterior['seed_normal'].copy()
    pos=real(take);i=ix[pos]
    fine=np.load(D/'seed.npz')['fine'][take]
    wide=np.zeros((len(pos),1024),np.float32)
    wide[:,:40]=p
    idx=np.arange(len(wide))[:,None]
    np.add.at(wide,(idx,parent[i]),-fine)
    np.add.at(wide,(idx,i),fine)
    assert np.max(np.abs(wide.sum(1)-1))<1e-5 and wide.min()>=-1.e-6
    return dict(web=geom(wide[W],web),gum=geom(wide[G],gum))
geomall=sparse1024()
# Added guard against vocabulary misses and tautology: estimate corrections over a
# seed-only word prior, and over a count table matched to both training corpora.
labelct=np.zeros((len(vocab),40),np.int32)
good=y>=0
np.add.at(labelct,(ids[:len(y)][good],y[good]),np.where(np.flatnonzero(good)>=o[28888],4,1))
def matched(points,truth):
    wi=real(points)
    freq=labelct[wi];init=np.zeros_like(freq,dtype=float)
    np.add.at(init,(np.arange(len(wi))[:,None],parent[ix[wi]]),wt[wi])
    add=freq+init
    unk=add.sum(1)==0
    add[unk]=labelct.sum(0)/labelct.sum()
    return [count(add.argmax(1)==truth),len(truth)]
matchedct=dict(web=matched(take[W],web[1]),fresh=matched(take[W][web[2]],web[1][web[2]]),sc=matched(sp,sy))
print('same-budget count + seed',matchedct,'sparse',geomall,'act',act)
print('intra',sub)
print('delta',delta['plain_normal'],delta['backoff'],delta['no_detail'])
rows=[]
for i,u in enumerate(web[0]):
    rows.append(dict(row=u[0],end=u[2],lemma=u[3],target=u[4],code=vocab[real(take[W])[i]],decisions={k:C[a['web'][i]]for k,a in pred.items()}))
selected=[]
for i,j in web[3]:
    selected.append([int(i),int(j),bool(np.all(pred['seed_normal']['web'][[i,j]]==web[1][[i,j]]))])
guard()
if sys.argv[1:]==['save']:
    e=Path('../outputs/FDT_GUIDED_SETS_20261217_evidence');e.mkdir()
    for f in ('LICENSE','SemCor_README'):shutil.copyfile(N/f,e/f)
    result=dict(metrics=scored,deltas=delta,activation=act,fine_probe=sub,sparse=geomall,count_baseline=matchedct,plan=r['plan_SHA'],exports=r['exports'])
    for file,v in [('summary',result),('alignment',dict(web=rows,pairs=selected,stim=names,labels=C))]:
        with (e/(file+'.json')).open('x')as fp:json.dump(v,fp,indent=1)
    with (e/'decisions.npz').open('xb')as fp:np.savez(fp,**{k+'_'+j:v for k,d in pred.items()for j,v in d.items()},sy=sy,pairs=pair,web=web[1],webpairs=web[3],words=real(sp),doc=doc)
guard()
