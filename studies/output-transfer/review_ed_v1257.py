"""V1257. Audit observed development scores and reconstruct the coverage bit set and English predictions."""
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
E=Path('../outputs/FDT_OUTPUT_TRANSFER_20261217_evidence')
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
for i in range(1240,1257):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i in (1247,1249))
    p=ob(i,'proposal')
    if i not in (1247,1249):assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))
import zipfile
for j in (1241,1243,1249,1250,1251,1252,1255):
    assert not any(x in s for x in ('targets.npz','vocab.json','score.npz','audit.npz','contrasts.npz','keys.json','choice.npz','diagnostic.npz')for s in ob(j,'proposal')['files'])
for j in (1240,1242,1245,1246,1248,1253,1254):
    assert not any(x in s for x in ('dev.npz','score.npz','dev_audit.npz')for s in ob(j,'proposal')['files'])
assert not (art(1247)/'model.npz').exists() and not (art(1249)/'pred.npz').exists()
prev=E.parent/'FDT_SHARED_CONTEXT_20261217_evidence'
assert sha(prev/'verified.json')=='76aaf57d169df09ecd589ffb949c3c9125a76431905de87d8127056aa0f77cd5'
for k,v in read(prev/'verified.json')['pins'].items():assert sha(prev/k)==v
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

checks0=ar(1233,'pred')['true']
a0=ar(1241,'pred');a1=ar(1243,'pred')
u=[ar(k,'pred')for k in (1250,1251,1252)]
h={k:np.concatenate([p[k]for p in u])for k in u[0]}
assert all(np.array_equal(f['base'],checks0)for f in (a0,a1,h))
cuts=[0,51200,102400,153559]
for j,a in enumerate(u):
    g=ob(1250+j,'boundary')
    assert cuts[j]==g['start'] and cuts[j+1]==g['end']and all(len(x)==cuts[j+1]-cuts[j]for x in a.values())
# Reconstruct pairs as a symmetric boolean matrix, without relying on the packed offsets.
ix=ar(1101,'targets')['at'];t=ar(1100,'fit')
p=np.unique(t['p'][ix],axis=0)
assert (t['pw'][ix]>0).all() and (np.diff(p,axis=1)>0).all()
graph=np.zeros((1024,1024),bool)
graph[p[:,:,None],p[:,None,:]]=True
assert np.array_equal(graph[np.tril_indices(1024,-1)],np.unpackbits(ar(1254,'edges')['bits']))
assert graph[np.tril_indices(1024,-1)].sum()==193009
test=ar(1100,'dev');f=ar(1100,'dev_audit')['family']
train=ar(1100,'fit_audit')['family'][ix]
route=ar(1255,'pred');missing=route['missing']
out=np.zeros(len(f),'i')
for j in range(0,len(f),2048):
    guard()
    sl=slice(j,j+2048)
    q=test['p'][sl];z=test['pw'][sl]>0
    mask=(~graph[q[:,:,None],q[:,None,:]])&z[:,:,None]&z[:,None,:]
    out[sl]=np.where(z.any(1),np.triu(mask,1).sum((1,2)),-1)
assert np.array_equal(out,missing)
assert (out[np.isin(f,train)]==0).all() and np.array_equal(out<0,f<0)
for src,key in [('missing','coverage'),('swap','tag_swap'),('random_missing','random_edges')]:
    assert np.array_equal(np.where(route[src]!=0,h['novel'],h['document']),route[key])
for tag in range(9):
    z=test['mark']==tag
    assert np.array_equal(np.sort(route['swap'][z]),np.sort(missing[z]))
pred=dict(**h,shared=a0['shared'],flip=a0['flip'],all_neg=a1['full'],all_linear=a1['linear'])
pred.update({k:route[k]for k in ['coverage','tag_swap','random_edges','neutral_blank']})
labels=np.asarray(V+['']);goldtext=labels[Y]
assert len(set(V))==1662 and ''not in V
vals={}
for k,v in pred.items():
    assert len(v)==153559 and min(v)>=0 and max(v)<1662
    vals[k]=labels[v[at]]==goldtext
    assert np.array_equal(vals[k],Y==v[at])
rng=np.random.default_rng(1257)
def summarize(data,mask,ids):
    guard()
    n=int(mask.sum())
    groups,rev,cnt=np.unique(ids[mask],return_inverse=True,return_counts=True)
    delta={}
    hits={k:int(x[mask].sum())for k,x in data.items()}
    cols=[('coverage','base'),('coverage','tag_swap'),('coverage','document'),('joint','unlinked'),('shared','base'),('joint','base')]
    a=np.stack([data[x][mask].astype(int)-data[y][mask]for x,y in cols],axis=1)
    base=np.zeros((len(cnt),len(cols)),'i')
    np.add.at(base,rev.reshape(-1),a)
    samples=[]
    for j in range(30):
        draw=rng.integers(0,len(cnt),(100,len(cnt)))
        samples.append(100*base[draw].sum(1)/cnt[draw].sum(1,keepdims=True))
    ci=np.percentile(np.vstack(samples),[2.5,97.5],axis=0)
    for j,(x,y)in enumerate(cols):
        delta[x+'_'+y]=dict(gain=int((a[:,j]>0).sum()),loss=int((a[:,j]<0).sum()),ci=ci[:,j].tolist())
        assert hits[x]-hits[y]==int(a[:,j].sum())
    return dict(n=n,hits=hits,delta=delta,groups=len(groups))
top={k:summarize(vals,m[k],docs)for k in ('all','supported','withheld_supported','strict_novel_supported','fit_seen','ambiguous','unknown_input','swap_different')}
idx=ar(1105,'diagnostic');a,b=idx['a'],idx['b']
assert np.array_equal(a,at[m['swap_different']]) and np.array_equal(f[a],f[b]) and np.array_equal(missing[a],missing[b])
ref=np.full(len(f),-1);ref[at]=np.arange(len(at))
i,j=ref[a],ref[b]
assert np.all((i>=0)&(j>=0)&(Y[i]!=Y[j])&(Y[i]>=0)&(Y[j]>=0))
held=~np.isin(f[a],train)
fixed=(word[i]==word[j])&(pos[i]==pos[j])&(docs[i]!=docs[j])&np.array([rows[l][3:5]==rows[r][3:5]for l,r in zip(i,j)])
known=set(zip(train,ar(1101,'targets')['y']))
both=np.array([((r,x)in known and (r,y)in known)for r,x,y in zip(f[a],Y[i],Y[j])])
pairval={k:t[i]&t[j]for k,t in vals.items()}
rank=ob(1256,'rank')
pairs={}
for name,t in [('all',a>=0),('fixed',fixed),('excluded',held),('both_targets',both),('other',~held&~both)]:
    res=summarize(pairval,t,f[a]);res['correct_roots']={k:len(set(f[a][t&v]))for k,v in pairval.items()}
    res['distinct_pairs']=len(set(tuple(sorted(w))for w in zip(a[t],b[t])))
    pairs[name]=res
    if name!='fixed':
        for k,q in rank.items():assert q[name]['both_top']['1']==res['hits'][k]
deltas=[]
for n in np.flatnonzero(fixed&((pairval['base']!=pairval['coverage'])|held)):
    deltas.append(dict(sites=[int(a[n]),int(b[n])],root_seen=bool(not held[n]),words=word[[i[n],j[n]]].tolist(),
      reference=goldtext[[i[n],j[n]]].tolist(),answers={k:labels[v[[a[n],b[n]]]].tolist()for k,v in pred.items()}))
support=m['supported']
detail={}
for name in ('supported','withheld_supported','strict_novel_supported'):
    q=m[name];refq=f[at[q]]
    detail[name]=dict(new=int((missing[at[q]]>0).sum()),empty=int((missing[at[q]]<0).sum()),unique_roots=len(set(refq)-{-1}),
     predicted={k:len(set(v[at[q]]))for k,v in pred.items()},correct_roots={k:len(set(f[at[q&v]])-{-1})for k,v in vals.items()})
info={str(k):ob(k,t)for k,t in [(1240,'contract'),(1242,'fit'),(1244,'split'),(1245,'stats'),(1246,'stats'),(1248,'fit'),(1253,'coverage'),(1254,'coverage'),(1255,'routing')]}
for val in info['1248'].values():val.pop('weights')
assert top['supported']['hits']['base']==4394 and pairs['all']['hits']['base']==54 and pairs['fixed']['n']==753
guard()
print('sample',len(p),len(at),len(deltas),len(seen))
print('stops',[(k,t['exit'])for k,t in checks.items() if t['exit']])
E.mkdir()
write('verification',checks);write('scores',dict(top=top,pairs=pairs,detail=detail,fit=info));write('rank',rank)
write('examples',deltas)
sources={p.name:sha(p)for p in Path('scripts').glob('*_ed_v12*.py')if re.search(r'_ed_v12(4[0-9]|5[0-7])\.py$',p.name)}
pins={p.name:sha(p)for p in E.glob('*.json')}
write('verified',dict(sources=sources,pins=pins,checked=len(seen),terminal=list(checks)))
print(sha(E/'verified.json'))
