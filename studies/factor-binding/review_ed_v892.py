"""V892. Independent scoring of frozen exports. No model calls or gradient updates."""
import sys,json,hashlib,collections,itertools
from pathlib import Path
def read(p):return json.loads(Path(p).read_bytes().decode('utf-8-sig'))
from ed_memory_v576 import Watch
w=Watch();w.check(True)
import os,time,shutil
os.environ['OPENBLAS_NUM_THREADS']='1'
st=time.monotonic()
def check():
    w.check()
    assert __debug__ and time.monotonic()-st<90 and shutil.disk_usage('.').free>110*2**30
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as file:
        for x in iter(lambda:file.read(2**20),b''):h.update(x)
    return h.hexdigest()
def data(i):return Path('research/artifacts/ed_v%d_dec16'%i)
def run(i):return Path('runs/ed_v%d_dec16'%i)
for v in [890,889]:
    d=run(v)
    status=read(d/'final_status.json')
    t=read(d/'root_terminal_native.json')
    assert len(t['seen'])==4 and not t['remaining']and t['ownerExit']==0 and status['exit_code']==0 and status['exit']['all_owned_processes_gone']and status['status']=='COMPLETE'
    assert t['sha']==sha(d/'plan.json')==read(d/'result.json')['plan_SHA']
    for f,h in read(d/'result.json')['exports'].items():assert sha(d/f)==h
    print(v,sha(d/'result.json'))
    check()
import numpy as np
R=read(data(888)/'scoring.json')
T=read(run(890)/'result.json')
print(T['calls'],T['seconds'],T['updates'],T['plan_SHA'])
z=np.load(run(889)/'features.npz')
off=z['offsets']

prev=Path('../outputs/FDT_TRANSFER_CONTRAST_20261216_evidence/combined.json')
pins=[(data(891)/'decoded.npz','eaf26d7964719a4dff60f363fd10aca4e3935e2c3250d4f4a4c64eea7bd1976c'),
      (data(891)/'checks.json','c72781ee6f3a3918b861826b7971d68e04dddd3c9e43cc99da82638fc5dbc28f'),
      (data(888)/'scoring.json','b281efbc92aafd8a7baf90e5f15c173be4ce9baba57c393d8a11d7d93595bcfd'),
      (data(881)/'scoring.json','a64e44e485f787adda7a4b8ec3a136ba7f8992840f93fec023948956eccd1158'),
      (prev,'642ee1eeec7b69f2ffbd5ac0517b8dfc874f583ecbf41dce965a78a877b9f0a3')]
for f,h in pins:assert sha(f)==h,f
from data_ed_v779 import tokenizer
tok=tokenizer()
assert np.array_equal(off,np.cumsum([0]+[len(r['ids'])for r in R]))
base=z['emitted']
assert np.array_equal(base,np.concatenate([r['ids']for r in R]))
g=np.load(data(891)/'decoded.npz')
def natural(a):
    data=read(Path('research/artifacts/ed_v881_dec16/scoring.json'))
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
    web=panel(2436,2872)
    gum=panel(2936,3341)
    target=panel(2872,2936)
    W=slice(1645,2763);Q=slice(2763,2827);G=slice(2827,None)
    assert len(web[0])==1118 and len(web[2])==142 and len(web[3])==47 and len(gum[0])==586
    assert read(Path('research/artifacts/ed_v881_dec16/select.json'))==[[i,v]for i,x in enumerate(R[2006:],2006)for u,v,q,l,y in x['hits']]
    m=describe(a['main'][W],a['kp'][W],web)
    del m['geometry'],m['selection']
    rho=np.zeros((len(a['ix']),1024))
    rho[np.arange(len(rho))[:,None],a['ix']]=a['weights']
    feats=dict(routing=rho,kp=a['kp'],kc=a['kc'],posterior=np.exp(a['main']-np.logaddexp.reduce(a['main'],axis=-1,keepdims=True)))
    m['geometry']={k:dict(ewt=geom(v[W],web),gum=geom(v[G],gum))for k,v in feats.items()}
    m['proposed_edits_on_scored_tokens']=int((a['role'][W].argmax(1)==5).sum())
    q=(a['main'][Q].argmax(1)==target[1]).reshape(16,2,2)
    m['prior_stimuli']=[int(q.sum()),int(q[:,0].all(1).sum()),int(q[:,1].all(1).sum())]
    prior=prev.with_name('decisions.json')
    assert sha(prior)=='8fd58864bb0ec4198a8b3186cdfd8a20ad4a15bd584e6b39178ed533475990e3'
    prevdec=read(prior)
    assert np.array_equal(prevdec['truth'],web[1])
    pred=a['main'][W].argmax(1)
    def difference(other,index):
        d=np.array([x[5]for x in web[0]])[index]
        j=(pred==web[1]).astype(int)[index]-(other==web[1]).astype(int)[index]
        ids=np.unique(d)
        sizes=np.array([(d==key).sum()for key in ids])
        dif=np.array([j[d==key].sum()for key in ids])
        rng=np.random.default_rng(892)
        b=rng.integers(len(ids),size=(5000,len(ids)))
        pp=100*dif[b].sum(1)/sizes[b].sum(1)
        return dict(docs=len(ids),gain=ct(j>0),loss=ct(j<0),pp=100*float(j.mean()),limits=np.quantile(pp,[.025,.975]).tolist())
    others={k:np.array(prevdec['arms'][k]['web'])for k in ['backoff','basic']}
    others['uniform']=np.load(run(890)/'uniform_252.npz')['main'][W].argmax(1)
    m['paired_delta']={k:dict(web=difference(y,np.arange(len(pred))),novel=difference(y,web[2]))for k,y in others.items()}
    return m
metrics=dict(backoff=read(prev)['metrics']['backoff'])
results={};raw=[dict(i=i,panel=r['panel'],source=r['text'])for i,r in enumerate(R)]
def ct(x):return int(np.count_nonzero(x))
word=np.array([35612,34552])
def evaluate(name,out,flip,a=None):
    groups={}
    mask=np.zeros(len(out),bool);expected=base.copy()
    for i,r in enumerate(R):
        p=[int(off[i]+r[s]) for s in ['site','site2']if s in r and r[s]>=0]
        y=[int(r[t])for t in ['label','label2']if r.get(t)!=None]
        assert len(p)==len(y) and all(base[u]==4207 for u in p)
        if p:expected[p]=word[y];mask[p]=True
        u=slice(off[i],off[i+1])
        raw[i]['target']=tok.decode(expected[u].tolist())
        raw[i][name]=tok.decode(out[u].tolist())
        if a is not None:
            raw[i][name+'_paired']=tok.decode(a['out_paired'][u].tolist())
        groups.setdefault(r['panel'],[]).append((i,p,y))
    m={}
    for kind,items in groups.items():
        check()
        ids=[i for i,p,y in items];sl=slice(off[min(ids)],off[max(ids)+1])
        assert len(ids)==max(ids)+1-min(ids)
        pos=np.array([u for i,p,y in items for u in p],int)
        gold=np.array([u for i,p,y in items for u in y],int)
        right=out[pos]==word[gold]
        whole=np.array([np.array_equal(expected[off[i]:off[i+1]],out[off[i]:off[i+1]])for i in ids])
        m[kind]=stat=dict(n=len(ids),sites=len(pos),word=ct(right),sentence=ct(whole),offsite=ct((out[sl]!=base[sl])&~mask[sl]),
               unchanged=ct(out[pos]==base[pos]),causal_flip=ct(right&(flip[pos]==word[1-gold])))
        if a is not None:
            stat['meaning']=ct(a['task_meaning'][pos].argmax(1)==gold)
            stat['neutral']=ct(a['out_neutral'][pos]==word[gold])
        if kind in ('fit','preserve','implicit'):continue
        for i,p,y in items:
            r=R[i];o=R[i^1]
            assert r['bit']^1==o['bit']and r['group']==o['group']and r['label']!=o['label']
            assert len(r['ids'])==len(o['ids']) and r['site']==o['site']
            if kind=='dual':assert r['site2']==o['site2'] and r['label2']!=o['label2']
        if a is not None:stat['donor_both']=ct(right&(a['out_paired'][pos]==word[1-gold]))
        v=whole.reshape(-1,2,2)
        stat.update(all_four=ct(v.all((1,2))),both_reference=ct(v.all(2)),both_order=ct(v.all(1)))
        if kind in ('long','distractor')and name=='factor':
            reads=np.stack([a['task_'+k][pos,0]for k in ['read1','read2']],axis=1)
            stat['bind_both_initial']=ct((reads<29).all(1))
            stat['bind_both_recent']=ct((reads>280).all(1))
            stat['bind_one_recent']=ct((reads>280).sum(1)==1)
            if kind=='distractor':
                stat['bind_curtain_order']=sum([tok.decode([R[i]['ids'][int(h)] for h in row]).strip()==['weight color','color weight'][R[i]['group']%2] and min(row)>280 for i,row in zip(ids,reads)]) 
                stat['bind_curtain_order']=int(stat['bind_curtain_order'])
        if kind=='distractor':
            same=np.array([R[i]['group']%2==1-R[i]['bit']//2 for i in ids])
            assert ct(same)==48
            for i in ids:
                row=R[i]
                a1,b1=('color','weight')[::(-1 if row['bit']//2 else 1)]
                u=row['text'].split('A separate note compared the ')
                assert len(u)==2 and u[0].index(a1)<u[0].index(b1)
                assert (u[1].index(a1)<u[1].index(b1))==same[i-ids[0]]
            stat.update(agree=ct(right&same),conflict=ct(right&~same))
    return m
for arm in ['factor','uniform']:
    check()
    a=dict(np.load(run(890)/(arm+'_252.npz')))
    metrics[arm]=natural(a)
    results[arm]=evaluate(arm,a['out_normal'],a['out_inverted'],a)
    print(arm,metrics[arm]['correct'],metrics[arm]['novel'])
for k in ['first','last']:
    results[k]=evaluate(k,g[k+'_normal'],g[k+'_inverted'])
for k,v in results['factor'].items():
    print(k,v,'uniform,first,last (word,exact)',[(a,results[a][k]['word'],results[a][k]['sentence'])for a in ['uniform','first','last']])
print('distractor',{a:t['distractor']for a,t in results.items()})
meta=dict(sources={str(f.name):h for f,h in pins if f.name!='scoring.json'},inputs={str(i):sha(data(i)/'scoring.json')for i in (881,888)},
          plans={str(i):sha(run(i)/'plan.json')for i in (889,890)},original=len(R),tokens=len(base),updates=T['updates'],rows=T['rows'],
          natural=metrics,controlled=results,after_inspection=['first','last'])
check()
if sys.argv[1:]==['save']:
    out=Path('../outputs/FDT_FACTOR_BINDING_20261216_evidence')
    out.mkdir(exist_ok=False)
    for k,v in [('combined',meta),('rows',raw)]:
        f=out/(k+'.json')
        with f.open('x',encoding='utf-8')as fp:json.dump(v,fp,sort_keys=True,indent=1,allow_nan=False)
        print(sha(f),f)
