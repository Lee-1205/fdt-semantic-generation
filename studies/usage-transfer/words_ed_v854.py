from pathlib import Path
from ed_memory_v576 import Watch
import collections,json,hashlib,math,time,shutil,os
w=Watch();w.check(True)
assert __debug__
start=time.monotonic()
def guard():
    w.check()
    assert time.monotonic()-start<100 and shutil.disk_usage('.').free>110*2**30
def read(f):return json.loads(Path(f).read_bytes().decode('utf-8-sig'))
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as file:
        for chunk in iter(lambda:file.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def d(v):return Path('runs/ed_v%d_dec16'%v)
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
runs={}
for v in (851,852):
    y=read(d(v)/'root_terminal_native.json');s=read(d(v)/'final_status.json')
    assert len(y['seen'])==4 and not y['remaining'] and y['ownerExit']==0 and s['status']=='COMPLETE' and s['exit']['all_owned_processes_gone']
    r=read(d(v)/'result.json');assert y['sha']==sha(d(v)/'plan.json')==r['plan_SHA']
    assert read(d(v)/'plan.json')['max_calls']==sum(r['calls'].values())
    for f,h in r['exports'].items():guard();assert sha(d(v)/f)==h
    runs[v]=dict(seconds=r['seconds'],calls=r['calls'],updates=r['updates'],plan=r['plan_SHA'],hashes=r['exports'])
    print(v,r['seconds'],r['calls'],r['updates'])
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from data_ed_v779 import tokenizer
tok=tokenizer()
A=a(839);D=d(841)
assert sha(A/'score.json')=='6584e8b1482e0e49a12aaad2ef7e1ff790c66de093ae41e6662f4f61f1823dfd'
X=read(A/'inputs.json');test=read(A/'score.json');train=read(A/'training.json')
features=np.load(d(840)/'features.npz')
off=np.cumsum([0]+list(map(len,X)))
assert len(X)==len(train)+len(test)==1782 and np.array_equal(off,features['offsets'])
base=np.load(D/'base.npy')
names=read(A/'design.json')
assert all(tok.decode(x)==t[2]for x,t in zip(X[960:],test))
assert sha(a(842)/'score.json')=='de8afebd345dac9b1abd4742e281f613f07400062bd5430ea348075b64977e7e'
X+=read(a(842)/'inputs.json');test+=read(a(842)/'score.json')
off=np.cumsum([0]+list(map(len,X)))
def row(b):return 960+b if b<822 else 2358+b-822
assert all(tok.decode(X[row(b)])==t[2]for b,t in enumerate(test))
assert np.array_equal(np.load(d(844)/'base.npy')[:44302],base)
def score(arm):
    z=dict(np.load(D/(arm+'.npz')))
    assert all(np.isfinite(x).all()for x in z.values())
    idx=z['noun'].argmax(-1);arg=z['arg'];gate=z['gate'].ravel()>0
    chan=z['channel'].argmax(-1)
    assert np.array_equal(np.where(gate,z['candidate'],base),z['pred'])
    stats=collections.defaultdict(collections.Counter)
    samples=[]
    for b,(gg,p,txt,expect,noun,other,tag)in enumerate(test):
        g,j,y,q,c,s,t=tag
        i=row(b)
        L=off[i];R=off[i+1]
        pp=z['pred'][L:R];tt=tok.encode_ordinary(expect)
        assert len(pp)==len(tt)
        u=tok.decode(pp.tolist());active=s in (0,1)
        bad=pp!=tt;basebad=base[L:R]!=X[i]
        assert (u==expect)==(not bad.any())
        note=dict(n=1,exact=int(not bad.any()),outside=int(bad.sum())-int(active and bad[g]),stray=int(gate[L:R].sum())-int(active and gate[L+g]),base_errors=int(basebad.sum()),base_exact=int(not basebad.any()))
        if j>=0:
            assert tok.decode([X[i][j]]).strip()==noun
            note.update(noun=int(idx[L+j]==y),named=1,absent=int(idx[L+j]==2))
        if active:
            assert X[i][g]==5060 and tt[g]==[5014,9852][s] and t==tt[g]
            ix=L+g;right=pp[g]==t
            note.update(word=int(right),needed=1,link=int(arg[ix]==j),wrong_link=int(arg[ix]==q),chan=int(chan[ix]==s),edit=int(gate[ix]),cand=int(z['candidate'][ix]==t),flip=int(right and z['flipped'][ix]==[9852,5014][s]),
                        aligned=int(right and idx[L+j]==y and arg[ix]==j),host=int(pp[g]==5014),carry=int(pp[g]==9852))
        if g>=0:
            note.update(unexpected=int(gate[L+g] and pp[g] not in (5014,9852)))
        if gg in ['near','neg','pre','post']:
            ordinal=((b%22)-2)%4
            if ordinal in (1,3):
                note.update(pair=int(right and samples[-1][3]['word']))
            if ordinal in (2,3):
                note.update(article_flip=int(pp[g]!=samples[-2][4]))
            if ordinal==3:note.update(four=int(right and all(u[3]['word']for u in samples[-3:])))
        if active:stats[('old_'if b<822 else 'new_')+str(p)].update(note)
        for k in [gg+'_'+str(p),gg]+([str(p),'all',('event'if s==0 else 'object')+'_'+str(p)]if active else ['no_edit']):
            stats[k].update(note)
        samples.append([txt,expect,u,note,int(pp[g])if g>=0 else None])
    return z,stats,samples
outcomes={};records={}
arms={852:['usage','mixed','inverse']}
neutral=[(row(b),t[-1][1],t[-1][2]) for b,t in enumerate(test) if t[0]=='neutral']
assert len(neutral)==72
I=[off[i]+tag[1]for i,tag in enumerate(train[:192])]
Y0=np.array([tag[2]for tag in train[:192]])
J=[off[i]+j for i,j,y in neutral]
Y1=np.array([y for i,j,y in neutral])
def direction(x):
    def unit(x):
        x=x.astype(np.float64)
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
    u=unit(x[I])
    cent=np.stack([u[Y0==y].mean(0)for y in [0,1]])
    axis=cent[0]-cent[1]
    delta=(unit(x[J])-cent.mean(0))@axis
    return [int(sum(h))for h in ((delta<0)==Y1).reshape(3,24)]
assert sha(a(850)/'score.json')=='42fe8d10be6f43e59bc2791ccb31fc04e5e3f592a6ad553b66d60e6f49daf29d'
X+=read(a(850)/'inputs.json')[512:]
off=np.cumsum([0]+list(map(len,X)))
extra=read(a(850)/'score.json')
assert len(X)==2834 and len(extra)==176
D=d(852);base=np.load(D/'base.npy')
assert np.array_equal(np.load(d(848)/'base.npy'),base[:73121])
geometry={};pernoun={}
for name in arms[852]:
    guard()
    z,stats,samples=score(name);pernoun[name]={}
    geom=direction(z['evidence'])
    idx=z['noun'].argmax(-1)
    for b,(g,txt,expect,js,edits,ys)in enumerate(extra):
        i=2658+b
        L,R=off[i:i+2]
        assert tok.decode(X[i])==txt
        tt=tok.encode_ordinary(expect)
        assert [(j,x) for j,x in enumerate(X[i]) if x!=tt[j]]==[(j,5060) for j in edits]
        pp=z['pred'][L:R];good=pp==tt
        u=tok.decode(pp.tolist())
        note=collections.Counter(n=1,exact=int(good.all()),base_err=int(sum(base[L:R]!=X[i])),needed=len(edits),named=len(js))
        mark=np.ones(len(tt),bool);mark[edits]=False
        note.update(dict(outside=int((~good&mark).sum()),stray=int(((z['gate'][L:R,0]>0)&mark).sum())))
        for j,y in zip(js,ys):
            note.update(dict(noun=int(idx[L+j]==y),absent=int(idx[L+j]==2)))
        for j,h,y in zip(js,edits,ys):
            assert tt[h]==[5014,9852][y]
            ix=L+h
            note.update(dict(link=int(z['arg'][ix]==j),word=int(good[h]),edit=int(z['gate'][ix,0]>0),cand=int(z['candidate'][ix]==tt[h]),aligned=int(good[h] and z['arg'][ix]==j and idx[L+j]==y),flip=int(good[h] and z['flipped'][ix]==[9852,5014][y])))
            n0=tok.decode([X[i][j]]).strip()
            pernoun[name].setdefault(n0,[]).append(int(good[h]))
        if edits:
            note['both']=int(good[edits].all())
            stats['fresh'].update(note)
        stats['fresh_'+g].update(note)
        samples.append([txt,expect,u,dict(note),[int(pp[h])for h in edits]])
    geometry[name]=geom
    outcomes[name]=stats;records[name]=samples
    assert len(pernoun[name])==16 and all(len(v)==12 for v in pernoun[name].values())
    print(name,geom)
    for k in ['old_0','old_1','new_1','old_2','new_2','neutral_1','fresh_neutral','fresh','fresh_long','fresh_pre','fresh_relative','fresh_reverse','fresh_sequence','long_1','far_1','relative_1','keep','noun_hold','other']:
        q=stats[k]
        print(k,*[q[t]for t in ['n','needed','noun','link','cand','edit','word','aligned','exact','stray']])
    del z
def web_readout():
    
    import itertools
    A=a(817)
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
    assert len(pairs)==47
    mapping=np.cumsum([0]+list(map(len,inputs[2436:2872])))
    key=np.array([mapping[i-2436]+j for i,j,*_ in select[:1118]])
    assert mapping[-1]==5024
    out={}
    for v,variants in arms.items():
        for name in variants:
            guard()
            raw=np.load(d(v)/(name+'.npz'))
            pred=raw['web'][key].argmax(-1)
            c=pred==Y[dev]
            out[str(v)+'_'+name]=dict(n=len(c),correct=n(c),unseen=[n(c[unseen]),len(unseen)],pairs=[sum(int(c[i]and c[j])for i,j in pairs),len(pairs)],triggered=int((raw['webgate']>0).sum()))
    return out
web=web_readout()
print(web)
print({n:[sum(v)for v in d.values()] for n,d in pernoun.items()})

# Tensor checks for every full snapshot. Read only.
guard()
import torch,sys
torch.set_num_threads(1)
guard()
P=Path('runs/ed_v821_dec16/balanced_510.pt')
parent=torch.load(P,weights_only=True,map_location='cpu')['model']
for v,variants in arms.items():
    plan=read(d(v)/'plan.json')
    assert sha(P)==plan['files'][plan['parent']]
    assert not plan['exact'] and not plan['gold_condition']
    for f,pin in plan['files'].items():
        guard()
        assert sha(f)==pin
    for name in variants:
        first=None
        for step in (144,288):
            guard()
            f=d(v)/(name+'_'+str(step)+'.pt')
            snap=torch.load(f,weights_only=True,map_location='cpu')
            assert snap['arm']==name and snap['step']==step==snap['cursor']==len(snap['history'])
            assert snap['rows']==32*step and snap['answers']==20*step and snap['accum']==0 and snap['scaler']is None
            assert snap['cpu'].numel()and snap['gpu'].numel() and snap['numpy']and snap['python']
            assert snap['plan']==runs[v]['plan']and snap['base']==plan['control']
            assert all(sorted(sum(snap['order'][k:k+24],[]))==list(range(768))for k in range(0,288,24))
            for k in ('cl','bias'):assert torch.equal(parent[k],snap['model'][k])
            for k in parent:assert torch.equal(parent[k],snap['model'][k])
            assert all(q.isfinite().all()for q in snap['model'].values())
            assert all(q['step']==step and q['exp_avg'].isfinite().all()and q['exp_avg_sq'].isfinite().all()for q in snap['optimizer']['state'].values())
            if step==144:first=snap['history'];cache=snap['model']['context_values']
            if step==288:assert torch.equal(snap['model']['context_values'],cache)
            if step==288:assert snap['history'][:144]==first
assert not torch.cuda.is_initialized()

for key in ('ix','mass','web'):
    vals=[np.load(D/(n+'.npz'))[key]for n in arms[852]]
    assert all(np.array_equal(vals[0],u)for u in vals[1:])
p=read(a(853)/'cpu_preflight_owned/final_status.json')
assert p['status']=='CPU_PREFLIGHT_PASS' and p['exit']['all_owned_processes_gone']and p['report']['calls']==8
assert p['report']['plan_SHA']==sha(a(853)/'proposal.json')
patch={}
extra=read(a(850)/'score.json')
X=read(a(850)/'inputs.json')
q=read(a(853)/'rows.json')
off=np.cumsum([0]+list(map(len,X[512:])))
idmap=[(b,j,y)for b,(g,txt,target,js,hs,ys)in enumerate(extra) if g!='long' for j,y in zip(hs,ys)]
assert [int(off[b]+j)+73121 for b,j,y in idmap]==q['ix']
truth=np.array([[5014,9852][y]for b,j,y in idmap])
ref=np.array(q['results']['replay'][0])
for k,(pp,cc,gg) in q['results'].items():
 pred=np.array(pp)

 patch[k]=dict(n=len(pred),word=int((pred==truth).sum()),cand=int((cc==truth).sum()),edit=sum(gg),changed=int((pred!=ref).sum()),opposite=int(((pred==np.where(truth==5014,9852,5014))&(ref==truth)).sum()))
assert np.array_equal(ref,np.load(D/'usage.npz')['pred'][q['ix']])
print('fixed',patch)
# Count baseline. Fit the verb-to-class association on A only, without fuzzy memory.
rows=X[:512]
pairs=read(a(850)/'pairs.json')
mapping={tok.encode_ordinary(' '+x)[0]:[i,k] for i,classes in enumerate(names)for k,words in enumerate(classes)for x in words}
for b,(g,txt,_,js,edits,ys)in enumerate(extra):
    for j,y in zip(js,ys):
        val=X[b+512][j]
        assert mapping.setdefault(val,[3,y])==[3,y]
assert len(mapping)==88
for n in [1,2,3]:
    keys=[k for k,(q0,_)in mapping.items() if q0==n]
    assert not any(set(keys).intersection(rr) for rr in (read(a(839)/'inputs.json')[:192]+read(a(842)/'inputs.json')[:576]))
verbset=sorted({x[j]for x,(j,k) in zip(rows,pairs)})
assert len(verbset)==20
nounset=sorted({x[k]for x,(j,k) in zip(rows,pairs)})
assert set(nounset)=={key for key,t in mapping.items()if t[0]!=2}
C=np.zeros((64,20))
for x,(h,j)in zip(rows,pairs):
    C[nounset.index(x[j]),verbset.index(x[h])]+=1
assert (C.sum(1)==8).all() and (C<=1).all()
lab=np.array([mapping[t] for t in nounset])
axis=C[(lab[:,0]==0)&(lab[:,1]==0)].sum(0)-C[(lab[:,0]==0)&(lab[:,1]==1)].sum(0)
baseline={}
for group in (1,3):
    select=lab[:,0]==group
    confidence=C[select]@axis
    baseline[group]=dict(n=int(select.sum()),ties=int(sum(confidence==0)),correct=int(sum((confidence<0)==lab[select,1])))
print('count',baseline)
print('traces')
for k in arms[852]:
    print(k,[(j,records[k][1122+j][2]) for j in (2,3,4,5,12,14,16)if records[k][1122+j][2].isascii()])
print('structures')
for t in ['simple','negative','pre','post','relative','time','quantity','reverse','long','sequence']:
    print(t,[(c['word'],c['exact'],c['outside'])for c in [outcomes[k]['fresh_'+t]for k in arms[852]]])
guard()
if 'write'in sys.argv:
    O=Path('../outputs/FDT_USAGE_TRANSFER_20261216_evidence')
    O.mkdir()
    for filename,payload in [('metrics',dict(runs=runs,web=web,geometry=geometry,arms=outcomes,patch=patch,pernoun=pernoun,baseline=baseline)),('predictions',records)]:
        f=O/(filename+'.json')
        with f.open('x')as file:json.dump(payload,file,sort_keys=True,indent=1)
        print(filename,sha(f))
