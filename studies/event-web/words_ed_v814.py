from words_ed_v800 import *
u=run(813);r=read(u/'result.json')
assert sha(u/'result.json')=='d4f91b1ea7a72d6f006ebe5785f004c3e0671e1e3f631b7105dbc041886a240a'
assert read(u/'final_status.json')['exit']['all_owned_processes_gone']
assert sha(u/'plan.json')==r['plan_SHA'] and r['updates']==1344 and r['calls']==1396
for f,h in r['exports'].items():assert sha(u/f)==h
res=dict(layers={},routes={},states={})
def usage(name,t):
    mu=t[:L].mean(0);sim=unit(t[:L])
    use=dict(active=int((mu>0).sum()),effective=float(torch.exp(-torch.special.xlogy(mu,mu).sum())),top=float(mu.max()),mean_cos=float((sim*sim.roll(29,0)).sum(1).mean()),dominant=int(mu.argmax()))
    res['routes'][name]=use;print(name,use)
usage('original',rho)
res['prediction']={}
groups={'train':trainix,'dev':np.arange(21370,L),'novel':np.array(idx),'strict':np.array(idx)[hidden],'ambiguous':tri[:,0]}
def metric(pred):
    ans={}
    for name,g in groups.items():
        mat=np.zeros((10,10),int);np.add.at(mat,(Y[g],pred[g]),1)
        ans[name]=dict(n=len(g),correct=int(mat.trace()),macro=float((mat.diagonal()/np.maximum(1,mat.sum(1)))[mat.sum(1)>0].mean()),matrix=mat.tolist())
    return ans
res['prediction']['constant']=metric(np.zeros(L,dtype=int))
for arm in r['arms']:
    history=[]
    for n in (84,168,252,336):
        m=torch.load(u/(arm+'_%03d.pt'%n),map_location='cpu',weights_only=True)
        assert m['cursor']==n and m['arm']==arm and m['plan']==r['plan_SHA'] and m['history']==r['arms'][arm]['history'][:n]
        assert all(torch.equal(torch.cat(m['batches'][i:i+84]).sort().values,torch.arange(21370))for i in range(0,336,84))
        assert len(m['optimizer']['state'])==(4 if arm in ['paired','shuffled']else 3)
        pp=m['pairs']
        assert pp.shape==(336,32,2) and pp.max()<21370 and (X['ids'][pp[:,:,0]]==X['ids'][pp[:,:,1]]).all()
        assert (Y[pp[:,:,0]]!=Y[pp[:,:,1]]).all()
        z1=m['model'];W,b,K1=[z1[k]for k in ['W','b','K']]
        assert (arm in ('direct','locked'))==torch.equal(K,K1)
        q=unit(F.linear((X['h'][:1024]-z1['center'])/z1['std'],W,b))
        mu=routing(q,K1).mean(0)
        history.append([n,float(mu.max()),float(mu[mu>0].numel()),float((K-K1).norm()/K.norm())])
        guard()
    res['states'][arm]=history
    with np.load(u/(arm+'.npz'))as f:
        raw=torch.from_numpy(f['logits'])
        qq=torch.from_numpy(f['query'])
        zz=torch.zeros(len(qq),1024).scatter_(1,torch.from_numpy(f['ix'].astype('int64')),torch.from_numpy(f['mass']))
    assert torch.allclose(qq[:1024],q,atol=1e-5)
    check=12*unit(qq if arm=='direct'else zz@V)@unit(z1['C']).T
    assert (raw-check).abs().max()<1e-4
    res['prediction'][arm]=metric(raw.argmax(1).numpy())
    if arm!='direct':res['prediction'][arm+'_roll']=metric((unit(zz@V.roll(313,0))@unit(z1['C']).T).argmax(1).numpy())
    usage(arm,zz)
    test(arm+'_q',qq,res['layers'])
    if arm!='direct':
        test(arm+'_rho',zz,res['layers'])
        test(arm+'_prior',zz@V,res['layers'])
    del zz,qq;guard()
train_ids=defaultdict(list)
for i in trainix:train_ids[rows[i][1]].append(i)
def maj(u):
    return Counter(Y[u]).most_common(1)[0][0] if u else 0
known=np.array([i for i in groups['dev'] if rows[i][1] in train_ids],dtype=int)
prior=np.array([maj(train_ids.get(r[1],[]))for r in rows])
groups['known']=known
groups['minority']=known[prior[known]!=Y[known]]
groups['majority']=known[prior[known]==Y[known]]
groups['dev_novel']=np.array([i for i in groups['dev'] if rows[i][1]not in train_ids])
def report(arm):
    with np.load(u/(arm+'.npz'))as f:return f['logits'][:L].argmax(1)
pred={k:report(k)for k in r['arms']}
pred['prior']=prior
def pairacc(y):
    by=defaultdict(list)
    for i in known:by[rows[i][1],rows[i][2]].append(i)
    matched=[]
    for ix in by.values():
        if len(set(Y[ix]))<2:continue
        for i in ix[1:]:
            if Y[i]!=Y[ix[0]] and doc['dev',rows[i][-3]]!=doc['dev',rows[ix[0]][-3]]:
                matched.append([ix[0],i]);break
    x=np.asarray(matched)
    return dict(n=len(x),both=int((y[x]==Y[x]).all(1).sum()),different=int((y[x][:,0]!=y[x][:,1]).sum()),correct=int((y[x]==Y[x]).sum()))
def bootstrap(y):
    by=defaultdict(list)
    for i in groups['dev']:by[doc['dev',rows[i][-3]]].append(i)
    dx=np.array([[int((y[v]==Y[v]).sum())-int((prior[v]==Y[v]).sum()),len(v)]for v in by.values()])
    a=np.random.default_rng(807).integers(len(dx),size=(5000,len(dx)))
    t=dx[a].sum(1);return dict(documents=len(dx),interval=np.quantile(100*t[:,0]/t[:,1],[.025,.975]).tolist())
for name,pr in pred.items():
    met=metric(pr);print('strict',name,met['strict']['correct']);res['prediction'][name]=dict(met=met,pairs=pairacc(pr),interval=bootstrap(pr))
    print(name,[(k,v['correct'],v['n'])for k,v in met.items()if k not in ['train','strict','novel']],pairacc(pr),bootstrap(pr))
# Report real word group preferences both train and dev, exclude same-lemma evidence from dev.
def transferred(M,tag):
    probs=np.zeros((1024,len(cats)))
    def collect(ix):
        q=np.zeros((1024,len(cats)))
        for j in range(10):q[:,j]=M[ix[Y[ix]==j]].sum(0)
        return q
    tr=collect(trainix);dv=collect(groups['novel'])
    dev_by=groups['novel'];train_frac=tr/np.maximum(1e-10,tr.sum(1,keepdims=True))
    votes=(M[dev_by]@train_frac)
    true=Y[dev_by]
    x=votes[np.arange(len(votes)),true]
    y=votes[np.arange(len(votes)),P0]
    res[tag]=dict(mean=float(x.mean()),null=float(y.mean()),p=float((1+sum(y.mean(1)>=x.mean()))/2000),argmax=int(sum(votes.argmax(1)==true)))
    print(tag,res[tag])
for key in ['paired','locked','shuffled']:
    with np.load(u/(key+'.npz'))as f:
        b=np.zeros((len(f['ix']),1024),dtype=np.float32)
        b[np.arange(len(b))[:,None],f['ix']]=f['mass']
    transferred(b,key)
transferred(rho.numpy(),'base')
def pair_indices():
    by=defaultdict(list)
    for i in known:by[rows[i][1],rows[i][2]].append(i)
    matched=[]
    for ix in by.values():
        if len(set(Y[ix]))<2:continue
        for i in ix[1:]:
            if Y[i]!=Y[ix[0]] and doc['dev',rows[i][-3]]!=doc['dev',rows[ix[0]][-3]]:
                matched.append([ix[0],i]);break
    x=np.asarray(matched)
    return x
pairs=pair_indices()
assert len(pairs)==111
a,b=pairs.T
actual=Y[a];other=Y[b]
def score(raw):
    diff=raw[a]-raw[b]
    margin=(diff[np.arange(111),actual]-diff[np.arange(111),other])
    return dict(wins=int(sum(margin>1e-5)),ties=int(sum(abs(margin)<=1e-5)),margin=float(margin.mean()),p=float((1+sum((margin*np.random.default_rng(812).choice([-1,1],size=(9999,111))).mean(1)>=margin.mean()-1e-7))/10000))
res['causal']={}
for v in (813,):
    assert read(run(v)/'final_status.json')['exit']['all_owned_processes_gone']
    m=read(run(v)/'result.json')
    for arm in m['arms']:
        fn=arm+'.npz';assert sha(run(v)/fn)==m['exports'][fn]
        with np.load(run(v)/fn) as f:
            raw=f['logits'];z=raw.argmax(1)
            r=score(raw)
            r.update(both=int(((z[a]==actual)&(z[b]==other)).sum()),examples=[dict(word=tok.decode([rows[i][1]]).strip(),row1=rows[i][4],row2=rows[j][4],gold=[cats[Y[i]],cats[Y[j]]],pred=[cats[z[i]],cats[z[j]]])for i,j in pairs])
            res['causal'][arm]=r
            print(arm,{k:l for k,l in r.items() if k!='examples'})
            if arm=='balanced':
                print([q for q in r['examples'] if q['gold']==q['pred']])
                tube=np.zeros((len(z),1024),np.float32)
                tube[np.arange(len(z))[:,None],f['ix']]=f['mass']
                pred=z
types=Counter(r[1]for r in rows[:21370])
stats=Counter(); 
for k in types:
    u=Y[train_ids[k]]
    stats['unique_type']+=int(len(set(u))==1)
    stats['train_correct']+=int(max(Counter(u).values()))
    stats['single']+=int(len(u)==1)
    stats['total']+=1
print(stats)
res['dataset']=stats
save(O/'word814.json',res)
