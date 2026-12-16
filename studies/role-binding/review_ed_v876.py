"""V876. Independently score stored roles, output and word geometry. No model calls or fitting."""
import os,sys,time,shutil,json,hashlib,collections
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
from ed_memory_v576 import Watch
w=Watch();w.check(True)
import numpy as np
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as fp:
        for b in iter(lambda:fp.read(2**20),b''):h.update(b)
    return h.hexdigest()
def a(v):return Path('research/artifacts/ed_v%d_dec16'%v)
d=Path('runs/ed_v872_dec16')
s=read(d/'final_status.json');n=read(d/'root_terminal_native.json')
assert s['status']=='COMPLETE' and s['exit']['all_owned_processes_gone'] and s['exit_code']==0
assert len(n['seen'])==4 and not n['remaining'] and n['ownerExit']==0
assert sha(d/'result.json')=='fdb14d7f5e3c8fd9b137fdcfa13b16a52e2ec8f073ed7e5f616f20ff05fedec6'
q=read(d/'result.json')
assert q['plan_SHA']==sha(d/'plan.json') and q['updates']==0 and sum(q['calls'].values())==1714
assert sha(d/'features.npz')==q['exports']['features.npz']
assert not read(d/'plan.json')['exact'] and not read(d/'plan.json')['gold_condition']
audit=dict(checkpoint=q['weights'],extraction=q['plan_SHA'],features=q['exports']['features.npz'],calls=q['calls'])
for v in range(872,876):
    guard()
    p=read(a(v)/'cpu_preflight_owned/final_status.json')
    assert p['status']=='CPU_PREFLIGHT_PASS' and p['exit']['all_owned_processes_gone'] and p['worker_exit_code']==0
    r=p['report']
    assert r['plan_SHA']==sha(a(v)/'proposal.json') and r['frozen'] and not r['CUDA_initialized'] and r['repeat']
    if v==872:continue
    assert r['updates']==0 and r['pred']==sha(a(v)/'pred.npz')
    if v>=874:assert r['model']==sha(a(v)/'model.pt')
    audit[str(v)]=r
for v,h in [(870,'2935b751997543fddd9e46dc6948edc79f28b52e84ca4ab0be3cd8fdcc9f5016'),(871,'5e2d541fca8dc99983c63687d3968322ff3c59ddf7542ac123638d09517920c9')]:
    assert sha(a(v)/'manifest.json')==h
    audit[str(v)]=h
for name,h in read(a(871)/'manifest.json')['hashes'].items():assert sha(a(871)/(name+'.json'))==h
for key,fn in [('scoring_sha','scoring'),('input_sha','inputs')]:
    assert read(a(870)/'manifest.json')[key]==sha(a(870)/(fn+'.json'))
z=np.load(d/'features.npz');f,g,t=[dict(np.load(a(v)/'pred.npz')) for v in (873,874,875)]
rows=read(a(871)/'train.json')+read(a(871)/'held.json')+read(a(870)/'inputs.json')
labels=read(a(871)/'supervision.json')+read(a(871)/'scoring.json')+read(a(870)/'scoring.json')
x=np.concatenate(rows);o=np.cumsum([0]+list(map(len,rows)));y=np.concatenate([l['expected']for l in labels])
assert len(rows)==len(labels)==len(set(map(tuple,rows)))==1952 and len(x)==75920
for u in [z,f,g,t]:assert np.array_equal(o,u['offsets'])
assert np.array_equal(x,z['emitted']) and np.array_equal(f['base'],x)
V=o[:-1]+np.array([l['verb']for l in labels]);T=o[:-1]+np.array([l['referent']for l in labels])
assert np.array_equal(V,np.flatnonzero(x!=y))
assert np.array_equal(f['prototypes'][[l['sense']for l in labels]],y[V])
panels=dict(A=(0,1152),B=(1152,1728),C=(1728,1824),D=(1824,1952))
info={};pairs={};fours={};terms={};spans={}
for panel,(l,h) in panels.items():
    idx=np.arange(l,h)
    pair=collections.defaultdict(list);four=collections.defaultdict(list);words=collections.defaultdict(list)
    patterns=collections.Counter()
    for i in idx:
        k=labels[i];r=rows[i]
        assert k.get('panel','D')==panel
        group=(k['family'],k['pair'][0])if panel=='D'else tuple(k['group'])
        order=k['pair'][1]if panel=='D'else k['order']
        pair[group+(order,)].append(i);four[group].append(i)
        p,b=k['ns'];assert b==p+3 and [r[p-1],r[p+1],r[p+2]]==[290,326,290]
        count=sum(r[j-1]==290 and r[j+1:j+3]==[326,290]for j in range(1,len(r)-3))
        patterns[count]+=1
        assert k['referent']in k['ns'] and k['sense']==order^k['ns'].index(k['referent'])
        for j,a0 in enumerate(k['ns']):
            words[r[a0]].append((int(o[i]+a0),j^order,j))
    for i,j in pair.values():
        assert len(rows[i])==len(rows[j]) and np.flatnonzero(np.array(rows[i])!=rows[j]).tolist()==[labels[i]['cue']]==[labels[j]['cue']]
        assert labels[i]['ns']==labels[j]['ns'] and labels[i]['verb']==labels[j]['verb']
        assert T[i]-o[i]!=T[j]-o[j] and y[V[i]]!=y[V[j]]
    assert all(len(j)==4 for j in four.values())
    assert all(len({r[1] for r in z0})==1 and {r[2]for r in z0}=={0,1} for z0 in words.values())
    assert all(not set(words)&set(other)for other in terms.values())
    terms[panel]=words;pairs[panel]=np.array(list(pair.values()));fours[panel]=np.array(list(four.values()))
    counts=np.add.reduceat(f['valid'].astype(int),o[:-1])[idx]
    assert (counts==(0 if panel=='C'else 2)).all()
    info[panel]=dict(rows=h-l,pairs=len(pair),quartets=len(four),nouns=len(words),patterns=dict(patterns),max_tokens=max(map(len,rows[l:h])),eligible_per_row=int(counts[0]))
# Compare word means across matched noun orders. The unit of analysis is a word type.
guard()
ix=z['ix'];wt=z['wt'];packet=z['packet']
assert np.allclose(wt.sum(1),1,atol=1e-5)
def norm(m):return m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1.e-12)
keys=np.array([k for group in terms.values()for k in group])
locs=[u for group in terms.values()for u in group.values()]
c=np.array([u[0][1]for u in locs])
X=np.array([r[0]for u in locs for r in u]);rho=np.zeros((len(X),1024))
rho[np.arange(len(X))[:,None],ix[X]]=wt[X]
assert np.allclose(rho@z['prior'],packet[X,:128],atol=2e-6)
indices=np.cumsum([0]+list(map(len,locs)))
splits=np.cumsum([0]+list(map(len,terms.values())))
parts={'routing':rho,'prior':packet[X,:128],'context':packet[X,128:]}
usage=np.array([f['usage_margin'][u[0][0]]for u in locs])
assert all(np.ptp(f['usage_margin'][[row[0]for row in u]])<1e-5 for u in locs)
means={}
for name,m in parts.items():
    m=norm(m.astype(float))
    means[name]=[]
    for side in (0,1):
        means[name].append(norm(np.stack([m[lo:hi][np.array([r[2]for r in u])==side].mean(0)for lo,hi,u in zip(indices,indices[1:],locs)])))
geom={};wordlog=[]
for panel,l,h in zip(panels,splits,splits[1:]):
    guard()
    signs=c[l:h]
    rng=np.random.default_rng(876)
    perm=np.stack([rng.permutation(signs) for _ in range(5000)])
    masks=np.vstack([signs,perm])
    sim=(masks[:,:,None]==masks[:,None,:])
    eye=np.eye(h-l,dtype=bool)
    same=sim&~eye
    form=dict(n=int(h-l),events=int((signs==0).sum()),objects=int(signs.sum()),usage_correct=int(((usage[l:h]<0)==signs).sum()))
    per=np.zeros((h-l,3),int)
    for col,(name,(first,second)) in enumerate(means.items()):
        combined=norm(first+second)
        left=first[l:h];right=second[l:h]
        cross=left@right.T
        gram=combined[l:h]@combined[l:h].T
        gap=(same*gram).sum((1,2))/same.sum((1,2))-((~sim)*gram).sum((1,2))/(~sim).sum((1,2))
        # Cross-type nearest neighbor. Opposite order identification uses the same term on purpose.
        neighbor=(gram-2*eye).argmax(1)
        near=(signs[neighbor]==signs)
        k=splits[1]
        prototypes=norm(np.stack([combined[:k][c[:k]==j].mean(0) for j in range(2)]))
        guess=(combined[l:h]@prototypes.T).argmax(1)
        per[:,col]=guess
        form[name]=dict(order_identity=int((cross.argmax(1)==np.arange(h-l)).sum()),
            closest_other_same_class=int(near.sum()),gap=float(gap[0]),shuffle_mean=float(gap[1:].mean()),
            exploratory_upper_p=float((1+(gap[1:]>=gap[0]).sum())/5001),
            train_center_correct=int((guess==signs).sum()),events_correct=int(((guess==0)&(signs==0)).sum()),
            objects_correct=int(((guess==1)&(signs==1)).sum()))
    geom[panel]=form
    for i,j in enumerate(range(l,h)):
        wordlog.append(dict(panel=panel,key=int(keys[j]),expected=int(c[j]),usage=int(usage[j]<0),centers=per[i].tolist()))
# Pool only within-split comparisons, never cross pairs of different panels.
# Balanced transfer accuracy weights the two classes equally. Splits preserved for label randomization.
evidence={}
rng=np.random.default_rng(879)
permutes={}
for panel,l,h in zip(panels,splits,splits[1:]):
    if panel=='A':continue
    permutes[panel]=np.stack([rng.permutation(c[l:h])for _ in range(5000)])
for col,name in enumerate(['routing','prior','context']):
    pred=np.array([u['centers'][col]for u in wordlog])
    null=np.zeros(5001)
    for panel,l,h in zip(panels,splits,splits[1:]):
        if panel=='A':continue
        null+=np.sum(pred[l:h]==np.vstack([c[l:h],permutes[panel]]),axis=1)
    expected=sum(geom[k][name]['train_center_correct']for k in 'BCD')
    assert null[0]==expected
    balanced=np.mean([sum(geom[k][name][cls+'_correct'] for k in 'BCD')/sum(geom[k][cls] for k in 'BCD')for cls in ('events','objects')])
    evidence[name]=dict(identity=sum(geom[k][name]['order_identity']for k in 'BCD'),correct=expected,
        neighbor_same=sum(geom[k][name]['closest_other_same_class']for k in 'BCD'),
        balanced=float(balanced),shuffle_mean=float(null[1:].mean()),exploratory_upper_p=float((1+(null[1:]>=expected).sum())/5001))
print(evidence)
# Post-hoc joint scoring. Require both the referent and the complete emitted row.
scores={};detail={};errors={}
family=np.array([l['family'] for l in labels])
def count(arr):return int(arr.sum())
for version,pack,modes in [(873,f,'edge position interaction no_kc unscoped'),(874,g,'full kp kc center no_flip short supported constrained'),(875,t,'ordered shared reverse same local')]:
    for mode in modes.split():
        guard()
        name=str(version)+'_'+mode
        if version==873:
            pos=pack[mode+'_pos']
            edits=np.add.reduceat((pos>=0).astype(int),o[:-1])
            assert (edits<=1).all()
            v=np.where(edits>0,np.add.reduceat(np.where(pos>=0,np.arange(len(x)),0),o[:-1]),-1)
            z0=np.where(edits>0,pos[v],-1)
            active=edits==1
        else:
            v,z0,active=pack[mode+'_link'].T
            active=active.astype(bool)
            assert ((v>=o[:-1])&(v<o[1:])&(z0>=o[:-1])&(z0<o[1:])).all()
        link=(v==V)&(z0==T)
        if version==875:
            ix0=pack[mode+'_pair']
            assert (ix0[:,0]<ix0[:,1]).all() and np.array_equal(z0,ix0[np.arange(len(ix0)),t['choice'].argmax(1)]+o[:-1])
        detail[name]=dict(verb=np.where(v<0,-1,v-o[:-1]).tolist(),role=np.where(z0<0,-1,z0-o[:-1]).tolist())
        for condition in ['usage','mixed','inverse']:
            prediction=pack[mode+'_'+condition]
            replay=x.copy()
            replay[v[active]]=f['prototypes'][(f[condition+'_margin'][z0[active]]<0).astype(int)]
            assert np.array_equal(replay,prediction)
            whole=np.add.reduceat((prediction!=y).astype(int),o[:-1])==0
            correct=link&whole
            misplaced=(prediction!=x);misplaced[V]=False
            stray=np.add.reduceat(misplaced.astype(int),o[:-1])
            wrong=prediction[V]!=y[V]
            key=name+'_'+condition
            detail[name][condition]=dict(actual=prediction[V].tolist(),ok=correct.astype(int).tolist())
            stats={}
            for panel,(l,h)in panels.items():
                idx=np.arange(l,h)
                stat=dict(verb=count(v[idx]==V[idx]),binding=count(link[idx]),active=count(active[idx]),stray=count(stray[idx]),
                    word=count(~wrong[idx]),whole=count(whole[idx]),joint=count(correct[idx]),both=count(correct[pairs[panel]].all(1)),all_four=count(correct[fours[panel]].all(1)))
                if condition=='usage':
                    stat['families']={}
                    for k in sorted(set(family[idx])):
                        ids=idx[family[idx]==k]
                        stat['families'][str(k)]=[len(ids),count(link[ids]),count(correct[ids])]
                stats[panel]=stat
            scores[key]=stats
        if name in ('874_full','875_ordered','875_same'):
            errors[name]={}
            for fam in ('long','distant'):
                mask=(family==fam)&~link
                assert (z0[mask]>=0).all()
                errors[name][fam]=dict(collections.Counter(map(str,x[z0[mask]].tolist())))
# Guard against confusing identity and category discrimination.
assert sum(geom[k]['n'] for k in 'BCD')==51
assert all(geom[k]['n']==geom[k][r]['order_identity'] for k in panels for r in means)
assert scores['873_position_usage']['D']['both']==0 and scores['873_position_usage']['D']['joint']<=64
assert scores['874_full_usage']['D']['joint']==128 and scores['874_full_usage']['B']['joint']==490
assert scores['875_ordered_usage']['B']['joint']==480 and scores['875_same_usage']['B']['joint']==512
assert scores['874_full_usage']['C']['active']==0
out=dict(transfer=evidence,audit=audit,panels=info,geometry=geom,metrics=scores,wrong_selected_ids=errors,
    rows=len(rows),tokens=len(x),raw_token_errors=count(z['emitted']!=x),posthoc=[875,876],updates=0)
print(json.dumps(errors))
for k in scores:
    if k.endswith('_usage') or '874_full' in k:
        print(k,[(panel,*[u[field] for field in ['binding','joint','both','all_four','whole','stray']]) for panel,u in scores[k].items()])
guard()
if sys.argv[1:]==['save']:
    dest=Path('../outputs/FDT_ROLE_BINDING_20261216_evidence')
    dest.mkdir()
    for name,item in [('metrics',out),('decisions',detail),('nouns',wordlog)]:
        file=dest/(name+'.json')
        with file.open('x')as fp:json.dump(item,fp,sort_keys=True,indent=1 if name!='decisions' else None,allow_nan=False)
        print(name,sha(file))
    guard()
