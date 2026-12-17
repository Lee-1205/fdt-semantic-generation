"""V1364. Recompute lexical and internal scores plus address coherence from independent stored evidence."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>105*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_ANCHOR_SENSE_20261217_evidence')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
checks={};seen={}
for i in range(1354,1364):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))

assert not any(x in k for k in ob(1359,'proposal')['files']for x in ('audit.npz','keys.json','score.npz','contrast','targets.npz','scoring.json','words.json','vocab.json'))
assert len(seen)>30
train,dev=[ar(i,'boundaries')for i in [1354,1355]]
assert len(np.intersect1d(train['doc'],dev['doc']))==0
tr=ar(1354,'objective');tt=tr['trip'];au=ar(1354,'audit')
assert len(np.unique(tt,axis=0))==98094
assert (np.diff(np.sort(au['doc'][tt]),axis=1)>0).all()
for k in ('surface','family'):assert np.all(au[k][tt]==au[k][tt[:,0:1]])
assert np.array_equal(ar(1100,'fit_audit')['family'][tr['site']],au['family'])
assert (np.abs(np.diff(np.sort(tt[:,1:],1),axis=1))>0).all()
assert np.array_equal(np.sort(tt,1),np.sort(tr['control'],1))
g=ar(1096,'model');r=ob(1096,'roots')
assert g['train'][au['family']].all() and np.array_equal(g['D'],ar(1113,'bank')['B'])
guard()
# Reconstruct the feature-only geometry from the frozen bank and the raw maps.
x=ar(1356,'encoded')
assert np.array_equal(x['X'][x['b'],:594],ar(1107,'fit')['X'])
m=ar(1357,'metric');out=ar(1358,'readout')
fit=ob(1357,'fit')
for name,j in [('near',594),('sentence',690),('doc',786),('sign',786)]:
    guard()
    F=x['X'][x['a'],201:j]
    assert np.array_equal(F.mean(0),m[name+'_mu']) and m[name].shape==(j-201,64)
    assert out[name].shape==(1106,1662) and np.isfinite(out[name]).all()
    assert fit[name]['error']<1e-8 and ob(1358,'solves')[name]['residual']<1e-8
del x,F,out
sc=ar(1104,'score');loc=sc['at'];meta=ar(1100,'dev_audit')
u=ar(1359,'pred');p={k:y for k,y in u.items()if y.ndim==1 and k!='swap'}
p['swap_all']=p['doc'][u['swap']];p['prior']=ar(1233,'pred')['true']
p['tree']=np.concatenate([ar(i,'pred')['primary'] for i in (1263,1264,1265)])
s=u['swap'];gold=np.full(len(s),-1,'i');gold[loc]=sc['reference']
assert np.array_equal(s,ar(1233,'pred')['swap'])
flag=(gold>=0)&(gold[s]>=0)&(meta['family']>=0)&(s!=np.arange(len(s)))
a=np.flatnonzero(flag&(gold[s]!=gold));b=np.flatnonzero(flag&(gold[s]==gold))
assert len(a)==2800 and len(b)==5829 and set(a)==set(loc[sc['swap_different']])
readout=ob(1361,'out')
same={}
for key,v in p.items():
    both=(gold==v)&(gold[s]==v[s])
    assert readout['pairs']['all']['hits'][key]==both[a].sum()
    same[key]=dict(both=int(both[b].sum()),different=int((v[b]!=v[s[b]]).sum()))
    for split,result in readout['top'].items():
        mask=loc[sc[split]]
        assert result['hits'][key]==(v[mask]==gold[mask]).sum()
assert same['tree']['both']==1902
senses=ob(1360,'semantic');items=ar(1360,'per_item')
idx=loc[ar('915b','contrasts')['triples']]
p0=ar(1100,'dev')
fixed=meta['family'][idx[:,0]]>=0
for v in (meta['family'],p0['p'],p0['pw'],p0['mark']):
    fixed&=np.all((v[idx]==v[idx[:,0:1]]).reshape(len(idx),-1),1)
assert fixed.sum()==6568 and np.array_equal(fixed,items['fixed'])
for name in ('near','sentence','doc','sign'):
    guard()
    a1,b1,c1=u[name+'_code'][idx.T].astype('f8')
    def cos(a,b):
        return np.einsum('ij,ij->i',a,b)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1.e-14)
    delta=cos(a1,b1)-cos(a1,c1)
    assert np.all(np.abs(delta[items[name]==.5])<1.5e-6)
    assert np.all((delta[items[name]==1]>0))and np.all((delta[items[name]==0]<0))
    for group,res in senses.items():
        mask=items[group];words=meta['surface'][idx[mask,0]];by=defaultdict(list)
        for word,value in zip(words,items[name][mask]):by[word].append(value)
        assert len(by)==res['words']and abs(100*np.mean([np.mean(t)for t in by.values()])-res['macro'][name])<1.e-8
guard()
v=ob(900,'keys')['vocab'];rev={w:i for i,w in enumerate(v)}
z=ar(900,'split');ids=[rev.get(w,1)for w in r];tag=z['ix'][ids,0];cat=z['parent'][tag]
ok=(z['weight'][ids,0]>.999)&(tag>=40)
assert ok.sum()==1655
edges=ar(1362,'edges');coh=ob(1362,'anchors');cond=ob(1363,'conditional')
for name in ('prior','residual'):
    h,i,j=edges[name+'_edges']
    assert np.all(ok[i]&ok[j])and np.all(i<j)
    assert np.all([r[k][:3]!=r[l][:3]and r[k]not in r[l]and r[l]not in r[k] for k,l in zip(i,j)])
    cross=g['train'][i]!=g['train'][j]
    for k,mask in [('all',h>=0),('across',cross),('fine',cat[i]==cat[j]),('fine_across',(cat[i]==cat[j])&cross)]:
        guard()
        fine=k.startswith('fine')
        labels=tag if fine else cat
        raw=(labels[i[mask]]==labels[j[mask]])
        groups=defaultdict(list)
        for col,y in zip(h[mask],raw):groups[col].append(y)
        score=np.mean([np.mean(values)for values in groups.values()])
        val=cond[name][k]['percent']/100 if fine else coh[name][k]['hit']
        assert abs(score-val)<1.e-10
sources={f.name:sha(f)for f in Path('scripts').glob('*_ed_v*.py')if f.stem.split('_v')[-1]in [str(i)for i in range(1354,1365)]}
assert len(sources)==22,len(sources)
results=dict(training=ob(1354,'stats'),dev=ob(1355,'summary'),metric=fit,semantic=senses,
             english=readout,retained=same,anchors=coh,within=cond)
guard()
write('scores',results);write('verification',checks)
write('verified',dict(sources=sources,pins={f:sha(E/f)for f in ['scores.json','verification.json']},files=len(seen),
    units=sum(q['report']['calls']for q in checks.values()),solves=sum(q['report']['solves']for q in checks.values()),
    observed_free=min(q['report']['min_free']for q in checks.values()),seconds=sum(q['report']['seconds']for q in checks.values()),stats=watch.stats))
print('VERIFIED',sha(E/'verified.json'),sha(E/'scores.json'),same)
