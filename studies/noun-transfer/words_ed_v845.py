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
for v in (840,841,843,844):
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
        if D==d(841)and b>=822:break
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
arms={841:['direct','linked','randomized'],844:['variable','distance','randomized']}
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
geometry={'v784':{k:direction(features[k])for k in ('packet','h')}}
alerts={};pop={}
for v,variants in arms.items():
    D=d(v);base=np.load(D/'base.npy')
    for name in variants:
        guard()
        arm=str(v)+'_'+name
        z,stats,samples=score(name)
        outcomes[arm]=stats;records[arm]=samples
        kp,kc=np.split(z['packet'].astype(np.float32),2,-1)
        assert np.allclose(np.linalg.norm(kp,axis=-1),1,atol=.002)
        assert np.allclose(np.linalg.norm(kc,axis=-1),1,atol=.002)
        h=np.zeros((len(I+J),1024))
        h[np.arange(len(h))[:,None],z['ix'][I+J]]=z['mass'][I+J]
        # sparse memberships, Kp and Kc independently. Same linear direction trained only on group 0.
        proj=np.zeros((max(I+J)+1,1024),np.float32)
        proj[I+J]=h
        geometry[arm]={k:direction(u) for k,u in [('Kp',kp),('Kc',kc),('sum',kp+kc),('weights',proj)]}
        del proj
        c=collections.Counter()
        for b,(gg,p,txt,expect,noun,other,tag)in enumerate(test):
            if gg not in ('long','far','relative') or (v==841 and b>=822):continue
            g,j=tag[:2];idx=int(z['arg'][off[row(b)]+g])
            if idx!=j:c[gg+' '+str(idx-g)+' '+tok.decode([X[row(b)][idx]])]+=1
        alerts[arm]=c.most_common(7)
        # In group 1 compare different noun types within the same neutral context.
        i=np.array(J[24:48])
        y=Y1[24:48]
        def by_class(X):
            rows=X.astype(float)
            rows/=np.maximum(np.linalg.norm(rows,axis=1,keepdims=True),1e-9)
            C=rows@rows.T
            u,v=np.triu_indices(len(C),1)
            within=(y[u]==y[v])
            return [float(x.mean())for x in [C[u,v][within],C[u,v][~within]]]
        U=h[len(I)+24:len(I)+48]
        unique=(U>0).sum(0)
        population=collections.defaultdict(list)
        for b0,ix0 in enumerate(U):
            for k0 in np.where(ix0>0)[0]:population[int(k0)].append(names[1][b0%2][b0//2])
        pop[arm]=dict(types=int((unique>0).sum()),more_than_one=int((unique>1).sum()),max_types=int(unique.max()),
            within_between=dict(Kp=by_class(kp[i]),Kc=by_class(kc[i]),weights=by_class(U)),members=dict(population))
        del z,kp,kc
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
print('v784',geometry['v784'])
for name,s in outcomes.items():
    print(name,*[[k,s[k]['n'],s[k]['noun'],s[k]['link'],s[k]['word'],s[k]['four'],s[k]['exact'],s[k]['stray']]for k in ['old_1','new_1','near_1','neg_1','pre_1','post_1','two_clauses_1']if k in s])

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
            assert snap['rows']==40*step and snap['answers']==20*step and snap['accum']==0 and snap['scaler']is None
            assert snap['cpu'].numel()and snap['gpu'].numel() and snap['numpy']and snap['python']
            assert snap['plan']==runs[v]['plan']and snap['base']==plan['control']
            assert all(sorted(sum(snap['order'][k:k+24],[]))==list(range(960))for k in range(0,288,24))
            for k in ('cl','bias'):assert torch.equal(parent[k],snap['model'][k])
            for k in ('K','V'):assert not torch.equal(parent[k],snap['model'][k])
            assert all(q.isfinite().all()for q in snap['model'].values())
            assert all(q['step']==step and q['exp_avg'].isfinite().all()and q['exp_avg_sq'].isfinite().all()for q in snap['optimizer']['state'].values())
            if step==144:first=snap['history']
            else:assert snap['history'][:144]==first
assert not torch.cuda.is_initialized()
failed=read(a(846)/'cpu_preflight_owned/final_status.json')
assert failed['status']=='STOPPED' and failed['exit']['all_owned_processes_gone']
ch=read(a(847)/'cpu_preflight_owned/final_status.json')
assert ch['status']=='CPU_PREFLIGHT_PASS' and ch['exit']['all_owned_processes_gone'] and ch['report']['calls']==6
assert sha(a(847)/'proposal.json')==ch['report']['plan_SHA']
ix,orig,gate,actual,*pred=read(a(847)/'rows.json')
assert len(ix)==192 and sum(gate)==189 and orig==pred[0]
actual=np.array(actual);gate=np.array(gate)
match=np.array([test[i][-1][-1] for i in ix])
assert (actual==match).sum()==154
assert [records['841_linked'][i][4] for i in ix]==actual.tolist()
patch={}
for name,r in zip(['replay','same','Kp','Kc','both','control'],pred):
    guard()
    patched=np.where(gate,r,actual)
    expected=(actual==match)&(patched==np.where(match==5014,9852,5014))
    s=ch['report']['measured'][name]
    assert expected.sum()==s['correct_to_other'] and (patched!=actual).sum()==s['changed']
    patch[name]=dict(s,blocks=[int(k.sum())for k in expected.reshape(12,16)])
print('switches',[(k,q['blocks'])for k,q in patch.items()])
for arm in pop:
    print(arm,{k:v for k,v in pop[arm].items()if k!='members'})
print('web',web)

print('conditional totals')
for name,m in outcomes.items():
    print(name,[m[k]['word']for k in ['old_1','old_2']],m['old_1']['article_flip'],m['old_1']['aligned'],m['old_2']['noun'],m['old_2']['absent'],m['long']['base_errors'],m['long']['exact'],m['long']['n'])
guard()
if 'write'in sys.argv:
    O=Path('../outputs/FDT_NOUN_TRANSFER_20261216_evidence')
    O.mkdir()
    for filename,payload in [('metrics',dict(runs=runs,web=web,geometry=geometry,arms=outcomes,alerts=alerts,anchors=pop,swap=patch)),('predictions',records)]:
        f=O/(filename+'.json')
        with f.open('x')as file:json.dump(payload,file,sort_keys=True,indent=1)
        print(filename,sha(f))
    print('guard',w.stats)
