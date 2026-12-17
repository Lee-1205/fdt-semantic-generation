"""V1238. Verify raw English outputs and compare same-stimulus interventions with identical sample weights."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>110*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_SHARED_CONTEXT_20261217_evidence')
import numpy as np


def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1)
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
checks={};seen={}
for i in range(1230,1238):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i==1234)
    p=ob(i,'proposal')
    if i!=1234:assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))
import zipfile
for j in (1233,1237):
    assert not any('targets.npz'in s or 'vocab.json'in s or 'score.npz'in s or 'audit.npz'in s or 'contrasts.npz'in s or 'keys.json'in s or 'choice.npz'in s for s in ob(j,'proposal')['files'])
for j in (1231,1232,1236):
    assert not any('dev.npz'in s or 'score.npz'in s or 'choice.npz'in s for s in ob(j,'proposal')['files'])
for k in ('readout.json','local_examples.json'):
    assert sha(art(1234)/k)==sha(art(1235)/k)
d=ob(900,'keys');t=ob(900,'scoring')['test'];o=ar(900,'split')['offsets']
def collect():
    z=zipfile.ZipFile('research/artifacts/ed_v898_dec17/semcor.zip')
    arr={}
    for i in sorted({v[2]for v in t}):
        guard();fn=d['documents'][i]
        assert int(hashlib.sha256(('899:'+fn).encode()).hexdigest(),16)%5==0
        text=z.read(fn).decode('latin1')
        for j,s in enumerate(re.findall(r'<s\s[^>]+>(.*?)</s>',text,re.S)):
            arr[i,j]=s
    out=[];omit=0
    for a,(tokens,ys,i,j)in enumerate(t):
        xx=[];labels={}
        for attr,x in re.findall(r'<(?:wf|punc)([^>]*)>([^<]*)</(?:wf|punc)>',arr[i,j]):
            attrs=dict(re.findall('([a-z]+)="([^"]*)"',attr));h=attrs.get('lexsn','')
            if h and ';'not in h and attrs.get('lemma'):labels[len(xx)]=(attrs['lemma'],h,attrs.get('pos',''))
            xx+=re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',x.lower().replace('_',' '))
        assert xx==tokens
        for b,c in ys:
            if b not in labels:omit+=1;continue
            lemma,sn,pos=labels[b]
            out.append((int(o[32229+a]+b-o[30894]),i,tokens[b],c,lemma,sn,pos))
    return out,omit
rows,omit=collect()
assert len(rows)+omit==28375
guard()
index=np.array([r[0]for r in rows])

m=ar(1104,'score');at=m['at']
assert np.array_equal(index-o[32229]+o[30894],at)
assert not set(row[1]for row in rows)&set(ob(944,'audit')['docs'])
lex=ob(942,'translation');terms=ob(1101,'score_only');V=ob(1101,'vocab');iv={s:i for i,s in enumerate(V)}
word=np.array([u[2]for u in rows]);docs=np.array([u[1]for u in rows]);pos=np.array([u[6]for u in rows])
gold=np.array([lex.get(u[4]+'%'+u[5],[-1])[0] for u in rows])
assert np.array_equal(gold,ar('946c','choice')['gold'])
Y=np.array([iv.get(terms[gid],-1)if gid>=0 else -1 for gid in gold])
assert np.array_equal(Y,m['reference'])
data=ar(1233,'pred');data.update(ar(1237,'outputs'))
pred={k:v for k,v in data.items()if v.ndim==1 and k!='swap'}
pred.update(balanced=ar(1111,'pred')['balanced'],signed=ar(1109,'pred')['signed'])
assert all(len(p)==153559 and 0<=p.min() and p.max()<1662 for p in pred.values())
v0=ob(1235,'readout');vals={}
guard()
# Verify every independent English match as a string.
labels=np.asarray(V+['']);goldtext=labels[Y]
for k,u in pred.items():
    vals[k]=labels[u[at]]==goldtext
    assert np.array_equal(vals[k],Y==u[at])
rng=np.random.default_rng(1238)
def interval(d):return np.percentile(100*d,[2.5,97.5]).tolist()
def meanrow(x):return float(np.mean(x))
def cluster(a,b,g):
    ids,idx,cnt=np.unique(g,return_inverse=True,return_counts=True)
    delta=a.astype(float)-b
    count=np.bincount(idx.reshape(-1),weights=delta)
    sel=rng.integers(0,len(ids),(3000,len(ids)))
    return dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),n_units=len(cnt),
                ci=interval(count[sel].sum(1)/cnt[sel].sum(1)))
def report(vals,mask,grp):
    guard()
    hits={k:int(v[mask].sum())for k,v in vals.items()}
    delta={a+'_'+b:cluster(vals[a][mask],vals[b][mask],grp[mask])for a,b in [
       ('true','signed'),('true','switch'),('true','control'),('paired','true'),
       ('paired','paired_control'),('paired','balanced')]}
    return dict(n=int(mask.sum()),hits=hits,delta=delta)
top={}
for part,obs in v0['english'].items():
    r=report(vals,m[part],docs)
    assert all(r['hits'][k]==h for k,h in obs['hits'].items())
    top[part]=r
X=ar(1107,'dev')['X'];audit=ar(1100,'dev_audit')
F=audit['family']
train=ar(1101,'targets')
roots=ar(1100,'fit_audit')['family'][train['at']]
known=set(zip(roots,train['y']))
g=np.full(len(X),-1,'i');g[at]=Y
a,b=[ar(1105,'diagnostic')[k]for k in ('a','b')]
assert np.array_equal(b,data['swap'][a]) and np.array_equal(X[a,:201],X[b,:201])
assert np.all((g[a]>=0)&(g[b]>=0)&(g[a]!=g[b]))
present=np.isin(F[a],roots)
covered=np.array([((F[i],g[i]) in known)+int((F[i],g[j])in known)for i,j in zip(a,b)])
eq=audit['surface'][a]==audit['surface'][b]
ref=np.full(len(X),-1);ref[at]=np.arange(len(at))
ia,ib=ref[a],ref[b]
same=(word[ia]==word[ib])&(pos[ia]==pos[ib])&(docs[ia]!=docs[ib])&np.array([rows[i][3:5]==rows[j][3:5]for i,j in zip(ia,ib)])
good={k:(g[a]==q[a])&(g[b]==q[b])for k,q in pred.items()}
pairs={}
for name,s in [('all',a>=0),('fixed',same),('seen',present),('excluded',~present),('both_targets',covered==2),('one_target',covered==1),('neither_target',covered==0)]:
    r=report(good,s,F[a])
    r['roots_hit']={k:len(set(F[a[s&y]]))for k,y in good.items()}
    r['unique_pairs']=len(set(tuple(sorted(p))for p in zip(a[s],b[s])))
    r['unique_sites']=len(set(a[s])|set(b[s]))
    if name in v0['pairs']:assert all(r['hits'][k]==h for k,h in v0['pairs'][name]['hits'].items())
    pairs[name]=r
# Retain just the local comparison with raw positions and both English choices.
examples=[]
for h,(i,j) in enumerate(zip(a,b)):
    if not good['paired'][h]and not good['true'][h]:continue
    examples.append(dict(words=word[[ia[h],ib[h]]].tolist(),sites=[int(i),int(j)],same=bool(same[h]),covered=int(covered[h]),
        correct=[V[g[i]],V[g[j]]],pred={k:[V[q[i]],V[q[j]]]for k,q in pred.items()}))

tri=ar('915b','contrasts')['triples']
for u,v,q in tri:
    assert len(set(docs[[u,v,q]]))==3 and rows[u][2:5]==rows[v][2:5]==rows[q][2:5]
    assert rows[u][5]==rows[v][5]!=rows[q][5]
i,j,k=at[tri.T]
sel=(F[i]>=0)&np.all(X[i,:201]==X[j,:201],1)&np.all(X[i,:201]==X[k,:201],1)
site=ar(1235,'items')
assert np.array_equal(sel,site['fixed'])
strict=sel&(pos[tri[:,0]]==pos[tri[:,1]])&(pos[tri[:,0]]==pos[tri[:,2]])
gap=(site['common']==0).all(1)
def dot(y):
    z=y.astype('f')
    return z/np.maximum(1e-7,np.linalg.norm(z,axis=1,keepdims=True))
def compare(y):
    A,B,C=map(dot,[y[i],y[j],y[k]])
    R=(A*(B-C)).sum(1)
    return np.where(np.abs(R)<=1.e-6,.5,(R>0).astype(float))
sims={k:compare(z)for k,z in [('original',X[:,201:]),('true',data['true_code']),('random',data['random_code']),('control',data['control_code'])]}
for k in ('original','true','random'):assert np.all(sims[k]==site[k])
def grouped(mask):
    key,idx,n=np.unique(word[tri[mask,0]],return_inverse=True,return_counts=True)
    q={k:np.bincount(idx.reshape(-1),weights=v[mask])/n for k,v in sims.items()}
    draw=rng.integers(0,len(n),(4000,len(n)))
    return dict(n=int(mask.sum()),words=len(n),values={k:dict(avg=meanrow(v),micro=meanrow(sims[k][mask]),ci=interval(v[draw].mean(1)),
      gain=interval((q['true']-v)[draw].mean(1)))for k,v in q.items()})
sense={}
for name,mask in [('all',i>=0),('fixed',sel),('zero_overlap',sel&gap),('pos',strict),('pos_no_overlap',strict&gap),('pos_reserved',strict&m['withheld'][tri].all(1))]:
    guard();sense[name]=grouped(mask)
    if name in v0['similarity']:
        assert abs(sense[name]['values']['true']['avg']-v0['similarity'][name]['values']['true']['macro'])<1.e-9
# Verify sign control changed the direction but preserved weights and all coordinates.
q=ar(1230,'pairs');flip=np.random.default_rng(1236).integers(0,2,len(q['train'])).astype(bool)
assert int(flip.sum())==ob(1236,'stats')['swapped']
assert abs(ob(1231,'fit')['true']['ridge']-ob(1236,'stats')['info']['ridge'])<1e-9
stats=dict(train=ob(1230,'audit'),projection=ob(1231,'fit'),main=ob(1232,'fit'),control=ob(1236,'stats'))
print('verified',len(checks),len(seen),len(examples),[(k,v['n'],v['hits']['paired'])for k,v in pairs.items()])
E.mkdir()
write('verification',checks);write('scores',dict(top=top,pairs=pairs,sense=sense,fit=stats))
write('detail',examples)
sources={p.name:sha(p)for p in Path('scripts').glob('*_ed_v123*.py')if re.search(r'_ed_v123[0-8]\.py$',p.name)}
pins={p.name:sha(p)for p in E.glob('*.json')}
write('verified',dict(sources=sources,pins=pins,checked=len(seen),terminal=list(checks)))
print(sha(E/'verified.json'))
