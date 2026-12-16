"""V880. Offline, all-row scoring after prediction. No model calls, no data export."""
from pathlib import Path
import os,json,sys,hashlib,shutil,time
os.environ['OPENBLAS_NUM_THREADS']='1'
from ed_memory_v576 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def read(p):return json.loads(Path(p).read_bytes().decode('utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30
def run(v):return Path('runs/ed_v%d_dec16'%v)
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
assert sha(a(817)/'gold.json')=='87a1901a80172bd2c55631a19efdabdf2fbd8722e8dd184daf9ba64722f58e51'
assert sha('research/artifacts/ed_v784c_dec16/train.npy')=='7faaeda212550949963c895a7c118a5a2cc3c0e82e7c4a873260f98d85c34dc4'
assert sha(a(879)/'checks.json')=='e7645777f95fc49f8729a0689144b108f256e789256d7a503b9af1894159efe0'
assert sha(a(879)/'baselines.npz')=='b49c1ef75f6311ef094bfb9970990f76d5128e7ffdcdc39f019241218ed782e4'
chk=read(a(879)/'cpu_preflight_owned/final_status.json')
assert chk['status']=='CPU_PREFLIGHT_PASS' and chk['exit']['all_owned_processes_gone']
assert chk['report']['n']==16
records={}
for v,h in [(821,'91305d5131d15058992400eda41be4f623aee60e8a37d39d21e522155e7e8c51'),(877,'b1bdc71bb35dfa0434c88ae256bf711d8ef5349f2e95c5f4fb9f44d3e8147b2d'),(878,'37d9756c183391698b74207f93315582ae0f16f0f91b81f67acc02f844cce2dc')]:
    d=run(v);s=read(d/'final_status.json');t=read(d/'root_terminal_native.json')
    assert s['exit']['all_owned_processes_gone'] and s['exit_code']==0 and s['status']=='COMPLETE'
    assert len(t['seen'])==4 and not t['remaining'] and t['ownerExit']==0
    assert sha(d/'result.json')==h
    r0=read(d/'result.json')
    assert r0['plan_SHA']==sha(d/'plan.json')
    if v!=821:records[str(v)]={key:r0[key] for key in ['plan_SHA','calls','seconds','exports','arms','updates','rows','base_updates']}
guard()

import numpy as np,itertools,collections
r=read('research/artifacts/ed_v817_dec16/gold.json')
tr=r['rows'][:2436]; dv=r['rows'][2436:2872]
seen={l for x in tr for u,v,q,l,y in x['hits']}
hits=[(x['doc'],tuple(x['ids'][u:v+1]),l,y,r['classes'].index(y))for x in dv for u,v,q,l,y in x['hits']]
g=collections.defaultdict(list)
for i,(d,k,l,y,v) in enumerate(hits):g[(k,y[0])].append(i)
pairs=[]
for ids in g.values():
 for i,j in itertools.combinations(ids,2):
    if hits[i][0]!=hits[j][0] and hits[i][-1]!=hits[j][-1]:pairs.append([i,j]);break
vocab=set(np.load('research/artifacts/ed_v784c_dec16/train.npy',mmap_mode='r')[:,:,0].flatten())
fresh=[i for i,t in enumerate(hits)if t[2]not in seen and t[3][0]=='n']
novel=[i for i in fresh if any(o not in vocab for o in hits[i][1])]

assert [len(pairs),len(fresh),len(novel)]==[47,129,46]
assert len(dv)==436 and all(t['split']=='dev' for t in dv)
assert not {x['doc']for x in tr}&{x['doc']for x in dv}
assert len({x['doc']for x in dv})==188 and len({x['doc']for x in tr})==347
idx=np.cumsum([0]+[len(x['ids'])for x in dv])
loc=[(i,u,v) for i,x in enumerate(dv)for u,v,*_ in x['hits']]
take=np.array([idx[i]+v for i,u,v in loc])
assert len(take)==len(set(take))==1118
assert [[2436+i,v]for i,u,v in loc]==[row[:2]for row in read(a(817)/'select.json')[:1118]]
truth=np.array([h[4]for h in hits])
pairs=np.array(pairs)
train_words=collections.defaultdict(set)
for x in tr:
    for u,v,q,l,y in x['hits']:train_words[tuple(x['ids'][u:v+1])].add(y)
trained=np.array([sum(hits[i][3]in train_words[hits[i][1]]for i in ij)for ij in pairs])
assert np.bincount(trained).tolist()==[4,15,28]
def window(x,u,v,gap):
    z=x['ids']
    return (tuple(z[max(0,u-gap):u]),tuple(z[v+1:v+1+gap]))
seen_window={window(x,u,v,2)for x in tr for u,v,*_ in x['hits']}
newenv=np.array([window(dv[i],u,v,2)not in seen_window for i,u,v in loc])
fresh=np.array(fresh);novel=np.array(novel)
single=np.array([len(h[1])==1 for h in hits])
lemma=np.array([h[2]for h in hits])
doc=np.array([h[0]for h in hits])
assert len(set(lemma[fresh]))==109
allidx=np.arange(len(hits))
used=set(k for row in tr for k in row['ids'])
sets=dict(web=allidx,new=fresh,cold=novel,warm=np.setdiff1d(fresh,novel),
    new_single=fresh[single[fresh]],new_context=fresh[newenv[fresh]],web_context=allidx[newenv],
    unseen_input=np.array([i for i in fresh if all(t not in used for t in hits[i][1])]),
    known=np.array([i for i,h in enumerate(hits)if h[2]in seen]),
    unseen_verb=np.array([i for i,h in enumerate(hits)if h[2]not in seen and h[3].startswith('v.')]))
assert set(sets['unseen_input'])<=set(fresh)
diag={};pred={};summary={};lexical={};audit={};pairlogic={}
def score(name,x):
    assert x.shape==(1118,40) and np.isfinite(x).all()
    y=x.argmax(1);pred[name]=y
    ok=y==truth
    u,v=pairs.T
    delta=((x[u,truth[u]]-x[u,truth[v]])-(x[v,truth[u]]-x[v,truth[v]]))
    joint=ok[pairs].all(1)
    row={k:int(ok[ids].sum())for k,ids in sets.items()}
    row.update(pairs=int(joint.sum()),both_seen=int(joint[trained==2].sum()),direction=int((delta>1e-5).sum()),
        ties=int((abs(delta)<=1e-5).sum()),same_answer=int((y[u]==y[v]).sum()),correct_in_pairs=int(ok[pairs].sum()),
        per_new_lemma=float(np.mean([np.mean(ok[fresh][lemma[fresh]==l])for l in np.unique(lemma[fresh])])))
    summary[name]=row
    pairlogic[name]=dict(ids=np.flatnonzero(joint).tolist(),margins=delta.tolist())
def representation(x):
    # Same supersense vs different supersense. Require different documents and lemmas.
    # Use only first single-piece review-TRAIN-unseen occurrence per lemma.
    keys={}
    for i in sets['new_single']:keys.setdefault(lemma[i],i)
    ids=np.array(list(keys.values()))
    X=x[ids].astype(float)
    S=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-10)
    sim=S@S.T
    def compute(t):
        score=[]
        for i,row in enumerate(sim):
            other=(doc[ids]!=doc[ids][i])
            same=row[(t==t[i])&other]
            different=row[(t!=t[i])&other]
            if not len(same) or not len(different):continue
            score.append(float(((same[:,None]>different).mean()+.5*(same[:,None]==different).mean())))
        return dict(unique=len(ids),eligible=len(score),auc=float(np.mean(score)))
    return compute(truth[ids])
for k,v in np.load(a(879)/'baselines.npz').items():score(k,v[take])
for ver in (821,877,878):
    root=run(ver)
    plan=read(root/'plan.json')
    exports=read(root/'result.json')['exports']
    for arm in plan['variants']:
        for step in (255,510):
            guard()
            k=arm+'_'+str(step)
            f=root/(k+'.npz')
            assert sha(f)==exports[f.name]
            data=dict(np.load(f))
            score(k,data['pred'][:1118])
            if step!=510:continue
            for field in ['kp','kc','query_logits','ctx','permuted','no_prior']:
                if field in data:score(k+'_'+field,data[field][:1118])
            full=pred[k];prior=pred[k+'_kp']
            active=data.get('kc_norm')
            diagnostic=dict(kc_changes=int((full!=prior).sum()),fix=int(((full==truth)&(prior!=truth)).sum()),harm=int(((full!=truth)&(prior==truth)).sum()),
                top_used=int(len(set(data['ix'][:1118,0]))))
            if active is not None:
                level=active[:1118,0]
                diagnostic.update(nonzero=int((level>0).sum()),new_active=int((level[fresh]>0).sum()),median=float(np.median(level)))
            diag[arm]=diagnostic
            rho=np.zeros((1118,1024));rho[allidx[:,None],data['ix'][:1118]]=data['wt'][:1118]
            lexical[arm]={n:representation(z)for n,z in [('routing',rho),('word',data['z']),('form',data['lex']),('neighbors',data['ctx_vector'])]}
def compare(p,q,ids):
    # Paired document-resampling interval; original point estimates count mentions.
    docs=np.unique(doc[ids])
    d=(pred[p][ids]==truth[ids]).astype(int)-(pred[q][ids]==truth[ids]).astype(int)
    a=np.array([sum(d[doc[ids]==k])for k in docs])
    b=np.array([sum(doc[ids]==k)for k in docs])
    rng=np.random.default_rng(880)
    draws=rng.integers(len(a),size=(3000,len(a)))
    diffs=a[draws].sum(1)/b[draws].sum(1)
    return dict(gain=int((d>0).sum()),loss=int((d<0).sum()),documents=len(docs),pp=100*d.mean(),limits_pp=(np.quantile(diffs,[.025,.975])*100).tolist())
for x,y in [('frequency_510','balanced_510'),('diffuse_510','frequency_510'),('diffuse_510','uniform_510'),
            ('diffuse_aux_510','uniform_aux_510'),('diffuse_510','backoff'),('diffuse_510','diffuse_255'),('diffuse_aux_510','diffuse_510')]:
    guard()
    audit[x+'__'+y]={key:compare(x,y,sets[key])for key in ['web','new']}
summary_data=dict(plans=records,checkpoints=read(a(879)/'checks.json'),counts={k:len(v)for k,v in sets.items()},summary=summary,
    changes=diag,geometry=lexical,contrasts=audit,trained_per_pair=np.bincount(trained).tolist(),pairs=len(pairs))
for key in ['lexical_510','balanced_510','form','neighbors','local_counts','backoff','frequency_510','diffuse_255','diffuse_510','diffuse_aux_510','uniform_510','uniform_aux_510']:
    print(key,summary[key])
print('geometry',[(k,*[round(v[q]['auc'],4)for q in ['word','routing','form','neighbors']])for k,v in lexical.items()])
print('diff',audit['diffuse_510__uniform_510'],audit['diffuse_510__backoff'])
print('counts',summary_data['counts'])
assert summary['frequency_510']['new']==20 and summary['diffuse_510']['new']==22 and summary['backoff']['new']==29
assert all(diag[k]['nonzero']==1118 for k in ['diffuse','diffuse_aux','uniform','uniform_aux'])
assert diag['frequency']['nonzero']==302 and summary['balanced_510']['web']==680
guard()
if sys.argv[1:]==['save']:
    o=Path('../outputs/FDT_WORD_CONTEXT_20261216_evidence')
    o.mkdir(exist_ok=False)
    for key,data in [('metrics',summary_data),('pairs',dict(pairs=pairs.tolist(),support=trained.tolist(),decisions=pairlogic)),('predictions',dict(truth=truth.tolist(),subsets={k:v.tolist()for k,v in sets.items()},out={k:y.tolist()for k,y in pred.items()}))]:
        path=o/(key+'.json')
        with path.open('x')as fp:json.dump(data,fp,allow_nan=False,sort_keys=True,indent=1 if key=='metrics' else None)
        print(key,sha(path))
    guard()
