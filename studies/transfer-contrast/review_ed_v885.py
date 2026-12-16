"""V885. Select on inner TRAIN documents before scoring the held sets. No model or optimizer calls."""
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
D=Path('runs/ed_v883_dec16')
E=Path('runs/ed_v882_dec16')
for t,h in [(D,'eb4eba79d506f6357c5b8a1ab1eef345520b8f810bef665b3c03a9965a308419'),(E,'b6e25e6742e7e0fb53bcd51c2040cbd867a56a43c4d53615a474c9e12f17dfa7')]:
    native=read(t/'root_terminal_native.json')
    status=read(t/'final_status.json')
    assert native['ownerExit']==0 and len(native['seen'])==4 and not native['remaining']
    assert status['status']=='COMPLETE' and status['exit']['all_owned_processes_gone'] and status['exit_code']==0
    assert sha(t/'result.json')==h and sha(t/'plan.json')==read(t/'result.json')['plan_SHA']
ck=read(B/'cpu_preflight_owned/final_status.json')
assert ck['status']=='CPU_PREFLIGHT_PASS' and ck['exit']['all_owned_processes_gone']
assert sha(B/'checks.json')=='0684bed738e91d7447dfca56b2366961c946be0400c333179b9212cac80dfdbc'
assert sha(B/'baselines.npz')=='12130f006a6749cab05aa526e3e8ddacb045534558fb5f7e8ba0f741305619db'
assert sha(A/'scoring.json')=='a64e44e485f787adda7a4b8ec3a136ba7f8992840f93fec023948956eccd1158'
assert sha(E/'features.npz')==read(E/'result.json')['exports']['features.npz']
checks=read(B/'checks.json')
plan=read(D/'plan.json')
result=read(D/'result.json')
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
chosen={};history={}
for arm in plan['variants']:
    scores=[]
    for step in plan['keep']:
        guard()
        name=arm+'_'+str(step);f=D/(name+'.npz')
        assert sha(f)==checks[name]['npz']==result['exports'][f.name]
        with np.load(f)as z:
            history[name]=describe(z['pred'][:1645],z['z'][:1645],inner)
        scores.append(history[name]['selection'])
    chosen[arm]=plan['keep'][int(np.argmax(scores))]
print('selection',chosen,[(k,round(v['selection'],4))for k,v in history.items()])
print('inner',history['paired_'+str(chosen['paired'])])

guard()
web=panel(2436,2872)
gum=panel(2936,3341)
target=panel(2872,2936)
W=slice(1645,2763);Q=slice(2763,2827);G=slice(2827,None)
assert len(web[0])==1118 and len(web[2])==142 and len(web[3])==47 and len(gum[0])==586
t=web[0];names=[x[3]for x in target[0][::4]]
assert len(names)==16
assert all(len(set(e[-1] for e in target[0][j:j+4]))==1 for j in range(0,64,4))
feature=np.load(E/'features.npz')
off=feature['offsets'];emitted=feature['emitted']
ids=np.concatenate([x['ids']for x in R])
assert np.array_equal(off,np.cumsum([0]+[len(x['ids'])for x in R]))
errors=[]
for i in np.flatnonzero(emitted!=ids):
    j=int(np.searchsorted(off,i,side='right')-1)
    errors.append([j,int(i-off[j]),int(ids[i]),int(emitted[i])])
sel=read(A/'select.json')
assert sel==[[i,v]for i,x in enumerate(R[2006:],2006)for u,v,q,l,y in x['hits']]
take=np.array([off[i]+j for i,j in sel])
packet=feature['packet'][take]
def routing(ix,wt):
    z=np.zeros((len(ix),1024),dtype=np.float32)
    z[np.arange(len(z))[:,None],ix]=wt
    return z
frozen= dict(prior=packet[:,:128],context=packet[:,128:],packet=packet,route=routing(feature['ix'][take],feature['wt'][take]))
geom0={key:dict(web=geom(z[W],web),gum=geom(z[G],gum))for key,z in frozen.items()}
def intervention(x):
    q=x[Q].reshape(16,2,2,40);y=target[1].reshape(16,2,2)
    pred=q.argmax(-1);ok=(pred==y)
    delta=(np.take_along_axis(q,y[:,:,:,None],-1)-np.take_along_axis(q,y[:,:,::-1,None],-1)).sum((2,3))
    return dict(correct=int(ok.sum()),near=int(ok[:,0].all(1).sum()),far=int(ok[:,1].all(1).sum()),
                both=int(ok.all((1,2)).sum()),near_direction=int((delta[:,0]>1.e-5).sum()),
                far_direction=int((delta[:,1]>1.e-5).sum()),near_flip=int((pred[:,0,0]!=pred[:,0,1]).sum()),
                far_flip=int((pred[:,1,0]!=pred[:,1,1]).sum()),invariant=int((pred[:,0]==pred[:,1]).sum()))
out={};trace={};stored={}
def score(key,x,z):
    m=describe(x[W],z[W],web)
    m.pop('selection')
    m.update(stimuli=intervention(x),gum=geom(z[G],gum))
    out[key]=m
    stored[key]=x[W].argmax(1)
    trace[key]=dict(web=stored[key].tolist(),stimuli=x[Q].argmax(1).tolist())
base=np.load(B/'baselines.npz')
for key,x in base.items():
    a=x[take-36838];score(key,a,a)
for arm,step in chosen.items():
    guard()
    z=dict(np.load(D/(arm+'_'+str(step)+'.npz')))
    score(arm,z['pred'],z['z'])
    r=routing(z['ix'],z['wt'])
    out[arm]['route']=dict(web=geom(r[W],web),gum=geom(r[G],gum))
    for key in ['kp','kc','permuted','no_prior']:
        score(arm+'_'+key,z[key],z[key])
res={}
def difference(k1,k2):
    t=web[0]
    def sample(index):
        docs=np.array([x[5]for x in t])[index]
        d=np.unique(docs)
        a=((stored[k1]==web[1]).astype(int)-(stored[k2]==web[1]).astype(int))[index]
        b=np.array([a[docs==x].sum()for x in d])
        n=np.array([(docs==x).sum()for x in d])
        rng=np.random.default_rng(885)
        rep=rng.integers(len(d),size=(3000,len(d)))
        x=b[rep].sum(1)/n[rep].sum(1)
        return dict(gain=int((a>0).sum()),loss=int((a<0).sum()),pp=100*float(a.mean()),limits=(100*np.quantile(x,[.025,.975])).tolist())
    res[k1+'__'+k2]=dict(web=sample(np.arange(len(t))),novel=sample(web[2]))
for k1,k2 in [('paired','basic'),('paired','uniform_paired'),('paired','backoff'),('uniform_paired','uniform_basic'),('basic','backoff'),('paired','paired_kp')]:
    difference(k1,k2)
def separation(zz):
    a=zz[Q].astype(float).reshape(16,2,2,-1)
    a/=np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)
    d=np.linalg.norm(a[:,:,0]-a[:,:,1],axis=-1)
    return dict(median=np.median(d,axis=0).tolist(),smaller=int((d[:,1]<d[:,0]).sum()))
sep={k:separation(x)for k,x in frozen.items()}
for k,s in chosen.items():
    z=np.load(D/(k+'_'+str(s)+'.npz'))
    sep[k]=separation(z['z'])
    trace[k]['correct_pairs']=[int(i)for i,(a,b)in enumerate(web[3])if stored[k][a]==web[1][a]and stored[k][b]==web[1][b]]
codec_train=Path('research/artifacts/ed_v784c_dec16/train.npy')
assert sha(codec_train)=='7faaeda212550949963c895a7c118a5a2cc3c0e82e7c4a873260f98d85c34dc4'
trained={tuple(a[a>=0].tolist())for a in np.load(codec_train,mmap_mode='r')[:,:,0]}
guard()
splits={}
for name,i,j in [('train',0,2006),('inner',2006,2436),('web',2436,2872),('shift',2872,2936),('gum',2936,3341)]:
    splits[name]=dict(sentences=j-i,documents=len(set(x['doc']for x in R[i:j])),tokens=int(off[j]-off[i]),
        overlap=sum(tuple(x['ids'])in trained for x in R[i:j]),errors=sum(i<=t[0]<j for t in errors),
        kept=sum(len(x['hits'])for x in R[i:j]))
for k,v in splits.items():print(k,v)
print(sep)
assert sum(v['errors']for v in splits.values())==len(errors)==10
assert all(v==252 for v in chosen.values()) and all(out[k]['stimuli']['far']==0 for k in chosen)
maxgap=max(max(q['max_gaps'].values())for q in checks.values())
print('max diff',maxgap)
m=dict(splits=splits,metrics=out,steps=chosen,inner=history,paired_changes=res,frozen=geom0,separation=sep,
       states=checks,gap=maxgap,source_plans=[read(t/'result.json')['plan_SHA']for t in [E,D]],
       training=result['arms'],calls=result['calls'],seconds=result['seconds'],updates=result['updates'])
raw=dict(truth=web[1].tolist(),novel=web[2].tolist(),pairs=web[3].tolist(),contrast=target[1].tolist(),
         names=names,arms=trace,errors=errors,classes=C)
if sys.argv[1:]==['save']:
    folder=Path('../outputs/FDT_TRANSFER_CONTRAST_20261216_evidence')
    folder.mkdir(exist_ok=False)
    for name,obj in [('metrics',m),('decisions',raw),('selected',chosen)]:
        file=folder/(name+'.json')
        with file.open('x')as fp:json.dump(obj,fp,allow_nan=False,sort_keys=True,indent=1)
        print(name,sha(file))
guard()
