from pathlib import Path
import json,hashlib,time,shutil,os,collections,random,itertools,math
os.environ["OPENBLAS_NUM_THREADS"]="1"
from ed_memory_v576 import Watch
w=Watch();w.check(True);t0=time.monotonic()
def guard():
    w.check()
    assert time.monotonic()-t0<100 and shutil.disk_usage('.').free>110*2**30
import numpy as np
def sha(f):h=hashlib.sha256();update_hash(h,f);return h.hexdigest()
def update_hash(h,f):
    with f.open('rb')as fd:
        for b in iter(lambda:fd.read(2**20),b''):h.update(b)
def read(f):return json.loads(f.read_bytes().decode('utf-8-sig'))
A=Path('research/artifacts/ed_v817_dec16')
D=Path('runs/ed_v819_dec16')
for v in [818,819,821,824]:
    d=Path(f'runs/ed_v{v}_dec16')
    root=read(d/'root_terminal_native.json');end=read(d/'final_status.json')
    assert root['remaining']==[] and len(root['seen'])==4 and root['ownerExit']==0 and end['status']=='COMPLETE'and end['exit']['all_owned_processes_gone']
    assert root['sha']==sha(d/'plan.json')==read(d/'result.json')['plan_SHA']
result=read(D/'result.json')
assert sha(A/'gold.json')=='87a1901a80172bd2c55631a19efdabdf2fbd8722e8dd184daf9ba64722f58e51'
g=read(A/'gold.json');select=read(A/'select.json');inputs=read(A/'inputs.json');train=read(A/'train.json')
classes=g['classes'];rows=g['rows']
seen=set();hits=[];labels=[];tags=[];modal=collections.defaultdict(collections.Counter);allc=collections.Counter()
for i,r in enumerate(rows):
    assert r['ids']==inputs[i]
    for u,v,s,l,y in r['hits']:
        key=tuple(r['ids'][u:v+1])
        if i<2436:
            seen.add(l)
            tags.append([i,v,classes.index(y)])
            modal[key][classes.index(y)]+=1;allc[classes.index(y)]+=1
        else:
            j=select[len(hits)]
            assert [j[0],j[1]]==[i,v] and inputs[j[2]]==list(key) and j[3]==v-u
            hits.append((i,r['doc'],s,l,key,y,r['split']))
            labels.append(classes.index(y)if y in classes else -1)
assert train==tags and len(hits)==1294
Y=np.array(labels);idx=np.arange(len(hits));dev=idx[:1118];new=idx[1118:1166];old=idx[1166:]
unseen=[i for i in dev if hits[i][3]not in seen]
base=np.array([(modal[h[4]]or allc).most_common(1)[0][0]for h in hits])
def groups(xs,key):
    d=collections.defaultdict(list)
    for i in xs:d[key(hits[i])].append(int(i))
    return d
pairs=[]
for k,xs in groups(dev,lambda h:(h[4],h[5][0])).items():
    candidates=[(i,j) for i,j in itertools.combinations(xs,2)if Y[i]!=Y[j]and hits[i][1]!=hits[j][1]]
    if candidates:pairs.append(candidates[0])
def n(z):return int(np.sum(z))
def acc(pred):
    c=pred==Y
    return dict(dev=n(c[dev]),unseen=n(c[unseen]),fresh=n(c[new]),pair=sum(int(c[i]and c[j])for i,j in pairs),changed=sum(int(pred[i]!=pred[j])for i,j in pairs),all4=n(c[new].reshape(-1,4).all(1)))
print(len(unseen),len(pairs),acc(base))
def diag(t,pairs):
    # two senses used by scorer only
    def diff(i,j):return t[i,Y[i]]+t[j,Y[j]]-t[i,Y[j]]-t[j,Y[i]]
    return [sum(int(c(diff(i,j)))for i,j in pairs) for c in (lambda x:x>1e-5,lambda x:x< -1e-5,lambda x:abs(x)<=1e-5)]
def subs(t,idx):
    scores=[]
    for i,j,k,l in idx.reshape(-1,4):
        a,b,c,d=t[[i,j,k,l]]
        margins=[a@b+c@d,a@c+b@d,a@d+b@c]
        scores.append(margins[0]-max(margins[1:]))
    return [n(np.array(scores)>1e-6),n(np.abs(scores)<=1e-6)]
def unroll(ix,mass):
    x=np.zeros((len(ix),1024),np.float32)
    x[np.arange(len(ix))[:,None],ix]=mass
    return x
def norm(x):return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-9)
newpairs=[(int(i),int(i+2))for i in new[::4]]+[(int(i),int(i+2))for i in new[1::4]]
# one query per exact BPE form, two different lemmas from other docs same POS, matched BPE length and count-bin.
def different():
    by={}
    rng=random.Random(820)
    def band(h):return int(math.log2(1+sum(modal[h[4]].values())))
    for i in dev:
        a=hits[i]
        if a[4]in by:continue
        can=[j for j in dev if a[3]!=hits[j][3]and a[1]!=hits[j][1]and hits[j][5][0]==a[5][0]and a[4]!=hits[j][4]]
        good=[j for j in can if Y[j]==Y[i]]
        rng.shuffle(good)
        for j in good:
            bad=[k for k in can if Y[k]!=Y[i]and hits[j][1]!=hits[k][1]and hits[j][3]!=hits[k][3]and len(hits[k][4])==len(hits[j][4])and band(hits[k])==band(hits[j])]
            if not bad:continue
            by[a[4]]=[int(i),int(j),int(rng.choice(bad))]
            break
    return list(by.values())
triples=different()
def score(x):
    x=norm(x[:1294])
    i,j,k=np.array(triples).T
    delta=(x[i]*(x[j]-x[k])).sum(1)
    return dict(w=n(delta>1e-6),tie=n(abs(delta)<=1e-6),l=n(delta< -1e-6),fresh=subs(x,new),old=subs(x,old),margin=float(delta.mean()))
def distribution(r):
    mass=r[dev].mean(0);active=mass[mass>0]
    return [len(active),float(np.exp(-(active*np.log(active)).sum())),float(active.max())]
orig=np.load('runs/ed_v818_dec16/features.npz')
off=orig['offsets']
pick=np.array([off[i]+j for i,j,_,_ in select])
oldr=unroll(orig['ix'][pick],orig['wt'][pick])
results=dict(baseline=acc(base),triples=triples,pairs=pairs,n_unseen=len(unseen),initial=dict(hidden=score(orig['h'][pick].astype(np.float32)),membership=score(oldr),usage=distribution(oldr)),conditions={})
def measure(a):
    stats={}
    for k in ['pred','query_logits','kp','kc']:
        t=a[k][:1294];u=a[k][1294:]
        stats[k]=dict(accuracy=acc(t.argmax(1)),isolated=acc(u.argmax(1)),margin=diag(t,pairs),fresh_margin=diag(t,newpairs))
    r=unroll(a['ix'],a['wt'])
    stats.update(membership=score(r),query=score(a['query']),z=score(a['z']),usage=distribution(r))
    return stats
for D in [D,Path("runs/ed_v821_dec16")]:
  result=read(D/"result.json")
  for f in sorted(D.glob('*.npz')):
    guard()
    assert sha(f)==result['exports'][f.name]
    a=np.load(f)
    results['conditions'][f.stem]=measure(a)
X=Path('research/artifacts/ed_v823_dec16')
assert sha(X/'labels.json')=='9b4d7ae7205892777775a69c2350eaf4f42225a7fd2c101511abe375bd0359e4'
xx=read(X/'inputs.json');lab=read(X/'labels.json')
assert len(xx)==len(lab)==128
for i in range(0,len(xx),2):
    assert sorted(xx[i])==sorted(xx[i+1])and lab[i][-1]==list(reversed(lab[i+1][-1]))
f=Path('runs/ed_v824_dec16/features.npz')
assert sha(f)==read(f.parent/'result.json')['exports'][f.name]
test=np.load(f)
locs=np.array([v[5] for v in lab])+test['offsets'][:-1,None]
targets=np.array([[classes.index(c)for c in v[6]]for v in lab])
def comp(scores,keep):
    y=targets[keep]
    z=scores[keep]
    preds=z.argmax(-1)
    correct=preds==y
    diff=np.take_along_axis(z,y[:,:,None],-1).squeeze(-1)-np.take_along_axis(z,y[:,::-1,None],-1).squeeze(-1)
    return dict(n=len(y),token=n(correct),both=n(correct.all(1)),order_robust=n(correct.reshape(-1,4).all(1)),changes=n(preds[:,0]!=preds[:,1]),margin=n(diff.sum(1)>1e-5),tie=n(np.abs(diff.sum(1))<=1e-5),margin_both=n((diff.sum(1)>1e-5).reshape(-1,2).all(1)))
tests={}
for arm in ('lexical','split','residual','balanced'):
    preds=test[arm][locs]
    tests[arm]={k:comp(preds,np.array([s[3]==k or s[1]==k or k=='all'for s in lab]))for k in ['short','long','all']+list(dict.fromkeys(s[1]for s in lab))}
results['reversal']=tests
def metrics(a):
    logits=a['pred']
    x=logits[:1294].argmax(1);z=logits[1294:].argmax(1)
    both=[(i,j)for i,j in pairs if modal[hits[i][4]][Y[i]]and modal[hits[j][4]][Y[j]]]
    matched=np.array([i for i in dev if modal[hits[i][4]][Y[i]]])
    other=np.array([i for i in dev if modal[hits[i][4]]and not modal[hits[i][4]][Y[i]]])
    unknown=np.array([i for i in dev if not modal[hits[i][4]]])
    assert list(map(len,[matched,other,unknown,both]))==[793,65,260,28]
    return dict(knownPair=[sum(int(x[i]==Y[i]and x[j]==Y[j])for i,j in both),*diag(logits,both)],
            parts=[n(x[t]==Y[t])for t in [matched,other,unknown]],corrections=n((x[dev]==Y[dev])&(z[dev]!=Y[dev])),regressions=n((x[dev]!=Y[dev])&(z[dev]==Y[dev])))
def inspect(r):
    # Hard strongest-anchor collision. Draw one occurrence per lemma, remove same-document comparisons.
    out=[]
    for pos in ['n','v']:
        ix=[v[0]for v in groups([i for i in dev if hits[i][5][0]==pos],lambda h:h[3]).values()]
        winners=r[ix].argmax(1)
        labels=Y[ix]
        left,right=np.triu_indices(len(ix),1)
        mask=np.array([hits[ix[i]][1]!=hits[ix[j]][1]for i,j in zip(left,right)])
        share=(winners[left]==winners[right])&mask
        agree=labels[left]==labels[right]
        out.append([len(ix),n(share),n(share&agree),n(mask),n(mask&agree)])
    return out
def savearr(name,rows):
    import csv
    with (output/name).open('x',encoding='utf-8-sig',newline='')as fp:
        writer=csv.writer(fp)
        for row in rows:writer.writerow(row)
def inventory(a):
    r=unroll(a['ix'],a['wt'])[:1118]
    words=groups(dev,lambda h:h[3])
    q=np.stack([r[ids].mean(0)for ids in words.values()])
    names=list(words.keys())
    for j in range(1024):
        peak=np.argsort(-q[:,j])
        ts=[names[t]for t in peak if q[t,j]>0]
        selected=np.flatnonzero(r[:,j])
        classes_mass=collections.Counter()
        for i in selected:classes_mass[hits[i][5]]+=float(r[i,j])
        yield [j,len(selected),len(ts),float(r[:,j].sum()),' / '.join(ts[:10]),json.dumps(classes_mass.most_common(4))]
base_h=norm(orig['h'][pick].astype(np.float32))
results['cosine_same_word_different_label']=float(np.mean([base_h[i]@base_h[j]for i,j in pairs]))
results['initial']['strongest']=inspect(oldr)
results['training_modal_ceiling']=sum(max(c.values())for c in [collections.Counter(y for i,j,y in train if inputs[i][j]==x)for x in set(inputs[i][j]for i,j,y in train)])
output=Path('../outputs/FDT_WORD_MEANING_20261216_evidence')
preds=[]
for v in [819,821]:
    D=Path('runs/ed_v%d_dec16'%v)
    for f in sorted(D.glob('*.npz')):
        guard()
        a=dict(np.load(f))
        stats=results['conditions'][f.stem]
        stats.update(**metrics(a),strongest=inspect(unroll(a['ix'],a['wt'])))
        if f.stem.endswith('_510'):
            for i,h in enumerate(hits):
                preds.append([f.stem,i,h[6],rows[h[0]]['sid'],h[2],h[3],h[5],classes[a['pred'][i].argmax()],classes[a['pred'][i+1294].argmax()]])
guard()
results['runs']={}
for v in [818,819,821,824]:
    d=Path('runs/ed_v%d_dec16'%v)
    p=read(d/'plan.json')
    r=read(d/'result.json')
    for name,hv in r['exports'].items():assert sha(d/name)==hv
    for name,hv in p['files'].items():
        guard()
        assert sha(Path(name))==hv
    results['runs'][str(v)]={k:r[k]for k in ('plan_SHA','calls','updates','seconds','exports','arms')if k in r}
assert not output.exists()
output.mkdir()
savearr('word_results.csv',[['arm','row','panel','id','word','lemma','label','context','single']]+preds)
for arm,v in [('balanced',821),('split',821),('fuzzy',819)]:
    a=np.load('runs/ed_v%d_dec16/%s_510.npz'%(v,arm))
    savearr('anchors_'+arm+'.csv',[['anchor','hits','lemmas','mass','top lemmas','weighted categories'],*inventory(a)])
rr=[['arm','word','pair','length','reverse','sentence','gold_1','gold_2','pred_1','pred_2']]
for arm in tests:
    t=test[arm][locs].argmax(2)
    for i,(sentence,word,j,sz,turn,pos,targets_) in enumerate(lab):
        rr.append([arm,word,j,sz,turn,sentence,*targets_,classes[t[i,0]],classes[t[i,1]]])
savearr('reversal.csv',rr)
with (output/'metrics.json').open('x')as fp:json.dump(results,fp,indent=2)
print(sha(output/'metrics.json'),results['training_modal_ceiling'],results['cosine_same_word_different_label'],results['initial']['strongest'])
for k,v in results['conditions'].items():
    if k.endswith('_510'):print(k,v['strongest'],v['parts'],v['knownPair'],v['corrections'],v['regressions'])
guard()
