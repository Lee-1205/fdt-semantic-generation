"""V1583. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_CONTEXT_BLEND_20261221_evidence')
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
for i in range(1570,1583):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    if i==1581:
        assert f['actual']['identity_verified'] and f['status']=='STOPPED' and f['exit']['all_owned_processes_gone']
        assert f['report'] is None and f['exit']['proxy_exit_code']==1
        p=ob(i,'proposal')
        for k,v in p['files'].items():
            if k not in seen:seen[k]=sha(k)
            assert seen[k]==v
        checks[i]=dict(stopped=True,exit=1,gone=True,plan=sha(art(i)/'proposal.json'),log=sha(art(i)/'cpu_preflight_owned/stderr.log'))
        continue
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i!=1572:assert not any(k.endswith(('labels.json','scoring.json','output.json')) for k in p['files'])
    if i not in (1572,1573):assert not any(k.endswith(('source.json','rows.npz')) for k in p['files'])
    if i in (1575,1578,1580):assert not any(k.endswith(('split.npz','_audit.npz','states.npz','analysis.npz')) for k in p['files'])
    if i>=1574 and i!=1576:assert not any(Path(k).name in ('train.npz','audit.npz','choice.npz','translation.json') for k in p['files'])
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))


def identical():
    # Labels are read only here, after the sealed inference-only run.
    data=ob(900,'scoring')['test'];meta=ob(900,'keys');c=ob(1565,'summary')
    labels=[[meta['classes'].index('n.'+w) for w in c[k]]for k in ['no','yes']]
    p=ar(1566,'pred');h=ob(1566,'contract');z=ar(1100,'dev')
    m=ar(1100,'dev_audit');tr=ar(1100,'fit_audit');b=ar(1355,'boundaries')
    assert not set(b['doc'])&set(ar(1354,'boundaries')['doc'])
    for k in range(5):
        for n in ('family','surface'):
            assert not np.intersect1d(tr[n][p['fit'][p['f']!=k]],m[n][p['g']==k]).size
    groups=defaultdict(lambda:[[],[]])
    for i,(row,lab,doc,j) in enumerate(data):
        if i%500==0:guard()
        assert doc==b['doc'][i]
        for r,y in lab:
            loc=b['o'][i]+r;f=m['family'][loc];w=m['surface'][loc]
            if f<0 or w<2 or not z['pw'][loc].any():continue
            assert meta['vocab'][w]==row[r]
            for s,cats in enumerate(labels):
                if y in cats:groups[w,f,z['mark'][loc]][s].append((loc,doc))
    detail=[];forms=[];strong=[];count=0;sites=set();seen_doc=set();pairs=0
    t=ar(1570,'diagnostic')['values'].astype('d')
    cols=['full','half','zeroDirect','context','balanced','diverse']
    out=t[:,[0,1,2,3,4,6]]
    assert np.allclose(out[:,0],p['score'][:,2],atol=1.e-6)
    assert np.allclose(out[:,3],p['score'][:,1],atol=1.e-6)
    assert np.allclose(out[:,1],.5*(out[:,0]+out[:,2]),atol=2.e-6)
    assert np.allclose(out[:,4:6],out[:,2:3]+t[:,[5,7]]*(out[:,0:1]-out[:,2:3]),atol=2.e-6)
    allstats=[];general=[]
    for side in [0,1]:
        rows=[u for val in groups.values()for u,_ in val[side]]
        assert len(rows)==len(set(rows))
        general.append(len(rows))
        allstats.append(((out[rows]>0)==bool(side)).mean(0))
    allstats=np.array(allstats)
    diag={}
    for key,(x,y)in groups.items():
        if not x or not y:continue
        ij=np.array([(a,b)for a,d in x for b,e in y if d!=e])
        if not len(ij):continue
        for ch in ['p','pw','mark']:
            q=z[ch][ij.flatten()]
            assert np.all(q==q[0])
        left,right=ij.T
        a=out[right];b1=out[left];diff=a-b1
        assert np.max(abs(diff[:,1:3]-diff[:,0:1]))<1e-6
        rank=np.where(abs(diff)<=1.e-6,.5,diff>0)
        hits=(a>0)&(b1<0);acc=((a>0).astype(float)+(b1<0))/2
        detail.append(np.stack([rank.mean(0),hits.mean(0),acc.mean(0),diff.mean(0),((a>0)==(b1>0)).mean(0)]))
        # For a signed score, the two endpoints straddle zero in the
        # correct order iff the signed separation exceeds the absolute midpoint.
        assert np.array_equal(hits, .5*diff > abs((a+b1)*.5))
        if meta['vocab'][key[0]] in ['book','light','interest','game','drive','stage']:
            diag.setdefault(meta['vocab'][key[0]],[]).append(dict(pairs=len(ij),both=hits.sum(0),mean_scores=np.stack([b1.mean(0),a.mean(0)])))
        forms.append(key[0]);sites.update(ij.flatten());seen_doc.update(d for a,d in x+y)
        count+=1;pairs+=len(ij)
        strong.append(min(len(set(d for a,d in t)) for t in [x,y])>=2)
    def aggregate(indices):
        ar=np.array(detail)[indices]
        u,inv,n=np.unique(np.array(forms)[indices],return_inverse=True,return_counts=True)
        vals=np.stack([ar[inv==k].mean(0)for k in range(len(u))])
        boot=np.random.default_rng(1566).integers(0,len(u),(5000,len(u)))
        rank=vals[:,0,:];sample=rank[boot].mean(1)
        def interval(mat,base=1):
            draw=mat[boot].mean(1)
            return np.quantile(draw-draw[:,base:base+1],[.025,.975],axis=0)
        return dict(groups=len(ar),rank_delta_half95=interval(rank),both_delta_half95=interval(vals[:,1,:]),both_delta_joint95=interval(vals[:,1,:],0),spellings=len(u),group_mean=ar.mean(0),spelling_mean=vals.mean(0),
                    spelling_rank95=np.quantile(sample,[.025,.975],axis=0),context_minus_half95=np.quantile(sample[:,3]-sample[:,1],[.025,.975]))
    return dict(examples=diag,cols=cols,gate_means=t[list(sites)][:,[5,7]].mean(0),rows=['ranking','both','balanced','margin','same_side'],general_n=general,general_acc=allstats,general_balanced=allstats.mean(0),training=ob(1570,'protocol')['rows'],sites=len(sites),docs=len(seen_doc),pairs=pairs,folds=h['folds'],
        all=aggregate(np.ones(count,bool)),more=aggregate(np.array(strong)))

def verify_bank():
    q=ar(1087,'train');audit=ar(1571,'audit');bank=ar(1571,'bank')
    V=ar(1528,'vectors');v=ob(1096,'roots');z=ob(942,'translation')
    j=audit['train'];a=audit['target'];f,h,y=audit['f'],audit['h'],audit['other']
    assert np.array_equal(h[a],q['h'][j])and not np.any(q['src'][j]>1)
    assert np.array_equal(np.bincount(a),bank['mass'])
    assert np.array_equal(bank['key'],V['prior'][np.unique(f)])
    assert np.array_equal(np.diff(bank['o']),np.unique(f,return_counts=True)[1])
    assert np.array_equal(bank['valid'],y>=0)
    allowed=defaultdict(set)
    for key,values in z.items():
        if '%1:'in key:allowed[values[0]].add(key.split('%')[0])
    observed=defaultdict(set)
    for word,tag in zip(f,h):
        assert v[word]in allowed[tag]
        observed[tag].add(word)
    for i,(word,tag,r)in enumerate(zip(f,h,y)):
        if i%1000==0:guard()
        if r<0:
            assert len(observed[tag])==1 and not bank['out'][i].any()
        else:
            assert r!=word and r in observed[tag]
            assert np.array_equal(bank['out'][i],V['residual'][r])
    idx=q['src'][j]==0
    assert np.array_equal(ar(900,'split')['labels'][q['at'][j[idx]]],audit['cat'][a[idx]])
    return ob(1571,'support')

def natural(version):
    col,ref,rotate=(3,0,7) if version==1574 else (4,3,5)
    data=ob(900,'scoring')['test'];b=ar(1355,'boundaries');prev=ar('946c','choice')
    assert len(data)==len(b['o'])-1 and not set(b['doc'])&set(ar(1354,'boundaries')['doc'])
    lab={b['o'][i]+r:y for i,(_,tags,d,_)in enumerate(data) for r,y in tags}
    assert len(lab)==len(prev['test'])==28375 and set(lab)==set(prev['test'])
    use=np.array([lab[j]<26 for j in prev['test']])
    p=prev['test'][use];gold=prev['gold'][use];doc=b['doc'][np.searchsorted(b['o'],p,side='right')-1]
    assert len(p)==12960 and len(np.unique(doc))==32
    audit=ar(1571,'audit');bank=ar(1571,'bank');q=ar(version,'natural')
    o=bank['o'];group=q['group'][p];size=np.diff(o)
    valid=bank['valid'];seen=group>=0
    base=q['full'][p];alt=q['alternative'][p]
    assert np.array_equal(seen,base[:,0]>=0)
    def stats(pred,eligible):
        h=audit['h'];ok=(pred>=0)&(h[pred]==gold[:,None])
        assert not np.any(ok[~seen])
        active=(pred[:,0]>=0);assert np.all(active[:,None]==(pred>=0))
        assert (pred[active]>=o[group[active],None]).all() and (pred[active]<o[group[active]+1,None]).all()
        assert eligible[pred[active]].all()
        k=np.where(seen,np.bincount(np.repeat(np.arange(len(size)),size),weights=eligible)[group],0)
        supported=set(zip(np.repeat(np.arange(len(size)),size)[eligible],h[eligible]))
        feasible=np.array([(g,t)in supported for g,t in zip(group,gold)])
        assert not ok[~feasible].any()
        def score(sel):
            u,inv,cnt=np.unique(doc[sel],return_inverse=True,return_counts=True)
            hits=np.zeros((len(u),ok.shape[1]),int);np.add.at(hits,inv.ravel(),ok[sel])
            idx=np.random.default_rng(1576).integers(0,len(u),(3000,len(u)))
            def ci(other):
                delta=(hits[:,col]-hits[:,other])[idx].sum(1)/cnt[idx].sum(1)
                return np.quantile(delta,[.025,.975])
            return dict(n=sel.sum(),docs=len(u),ceiling=feasible[sel].sum(),hits=ok[sel].sum(0),
                delta_doc95_freq=ci(0),delta_doc95_prior=ci(ref),delta_doc95_rotate=ci(rotate),flip=((pred[:,col]!=pred[:,0])&sel).sum(),
                rescue=(ok[:,col]&~ok[:,0]&sel).sum(),damage=(~ok[:,col]&ok[:,0]&sel).sum())
        # Same predicted root, spelling and inflection, different documents and distinct gold senses.
        groups=defaultdict(list)
        u=ar(1100,'dev_audit')['surface'][p];mark=ar(1100,'dev')['mark'][p]
        for i in np.flatnonzero((k>1)&(gold>=0)):groups[group[i],u[i],mark[i]].append(i)
        paired=[];pairs=0;paired_unique=[];paired_feasible=[]
        for ids in groups.values():
            left,right=np.triu_indices(len(ids),1);a=np.array(ids)[left];d=np.array(ids)[right]
            keep=(doc[a]!=doc[d])&(gold[a]!=gold[d])
            if not keep.any():continue
            x,y=a[keep],d[keep]
            both=ok[x]&ok[y];pairs+=len(x);paired.append(both.mean(0))
            change=pred[x]!=pred[y];paired_unique.append(change.mean(0))
            assert not both[:,0].any()
            fit=feasible[x]&feasible[y]
            if fit.any():paired_feasible.append(both[fit].mean(0))
        return dict(all=score(np.ones(len(p),bool)),applicable=score(active),multi=score(k>1),
            groups=len(paired),pairs=pairs,paired=np.mean(paired,0),changed=np.mean(paired_unique,0),
            possible_groups=len(paired_feasible),paired_supported=np.mean(paired_feasible,0))
    return dict(methods=ob(version,'protocol')['methods'],documents=len(set(doc)),mapped=(gold>=0).sum(),
            full=stats(base,np.ones(len(valid),bool)),alternative=stats(alt,valid))
def authored(version,regular=False):
    s=ob(1572,'source');t=ob(1572,'labels');d=ob(version+1,'output')
    if regular:
        fixed=ob(1580,'read'+str(version))
        for k in ('direct','negate'):
            assert all(not prev or prev==next0 for prev,next0 in zip(d[k],fixed[k]))
        d.update(fixed)
    names=ob(version,'protocol')['variants'];n=len(s);idx={(j,b,m):i for i,(j,b,m,k,y) in enumerate(t)}
    assert len(idx)==n==80
    pk=ar(version,'packet');exchange=ar(version,'exchange');p=ar(version,'inspect')
    rows=d['direct'];turn=d['negate'];v=ob(1096,'roots');audit=ar(1571,'audit')
    assert not any(d['object_removed'])and not any(d['verb_removed'])
    assert set(pk)=={'detail','style','names','roles','scope','valid'}
    assert not pk['names'].any() and np.isfinite(pk['roles']).all()
    match=[];routed=[]
    for j,(key,b,m,k,y)in enumerate(t):
        assert s[j][k] not in y
        match.append(p['sites'][j,2]-ar_o[j]==k)
        routed.append(int(p['group'][j]>=0))
    main=names.index('alternative_gate' if version==1574 else 'alternative_calibrated')
    def form(i,r,targets):
        k=t[i][3]
        return r in [' '.join(s[i][:k]+[w]+s[i][k+1:])for w in targets]
    def check(i,row,expected):
        return form(i,row,expected) if expected else row==' '.join(s[i])
    def toggled(i):
        key,b,m,_,_=t[i]
        return idx[key,b,1-m]
    pairs=[(idx[k,0,m],idx[k,1,m])for m in range(2)for k in range(20)]
    stats={};examples=[];ordered=range(n)
    for c,name in enumerate(names):
        guard()
        q=rows[c*n:(c+1)*n]
        alt=[t[i][-1] if c else None for i in ordered]
        good=np.array([check(i,r,alt[i])for i,r in enumerate(q)])
        both=np.array([good[i]and good[j]for i,j in pairs])
        assert np.array_equal(pk['style'][:n],pk['style'][c*n:(c+1)*n])
        assert np.array_equal(pk['detail'][:n],pk['detail'][c*n:(c+1)*n])
        assert np.array_equal(np.delete(pk['roles'][:n],6,axis=1),np.delete(pk['roles'][c*n:(c+1)*n],6,axis=1))
        if c:
            pred=p['full' if c<=8 else 'alternative'][:,(c-1)%8]
            expected=[v[audit['other'][j]]if j>=0 and audit['other'][j]>=0 else None for j in pred]
            assert all(not s1 or w for w,s1 in zip(expected,q))
            spoken=[i for i,text in enumerate(q) if text]
            consistent=sum(check(i,q[i],[expected[i]]) for i in spoken)
            repeated=sum(q[i]==' '.join(s[i])for i in spoken)
            right_role=sum(w in t[i][-1]for i,w in enumerate(expected))
            changed=sum(expected[i]!=expected[j]for i,j in pairs)
        else:
            consistent=int(good.sum());repeated=0;right_role=None;changed=0
        flip=[check(toggled(i),turn[c*n+i],alt[i]) for i in ordered]
        stats[name]=dict(emitted=sum(bool(r)for r in q),correct=good.sum(),both=both.sum(),affirmative=both[:20].sum(),
            negative=both[20:].sum(),both_polarities=(both[:20]&both[20:]).sum(),selected=right_role,
            flip=sum(flip),consistent=consistent,original_repeated=repeated,changed=changed)
        if c==main:
            for i in range(n):
                examples.append(dict(source=' '.join(s[i]),result=q[i],intended=alt[i],match=good[i]))
    offset=n*len(names);col=(main-1)%8
    x,y=exchange['recipient'],exchange['donor']
    swap={(int(i),int(j)):k for k,(i,j)in enumerate(zip(x,y))}
    assert np.array_equal(exchange['out'],p['alternative'][y,col])
    for field in ['style','scope','detail','names']:
        assert np.array_equal(pk[field][offset:],pk[field][x])
    assert np.array_equal(np.delete(pk['roles'][offset:],6,axis=1),np.delete(pk['roles'][x],6,axis=1))
    assert np.array_equal(pk['roles'][offset:,6],pk['roles'][main*n+y,6])
    r0=[];r1=[];r2=[];r3=[];dif=[]
    for i,j in pairs:
        for a,b in ((i,j),(j,i)):
            original=rows[main*n+a]
            swapped=rows[offset+swap[a,b]]
            r0.append(form(a,original,t[a][-1]))
            r1.append(form(a,swapped,t[a][-1]))
            r2.append(form(a,swapped,t[b][-1]))
            r3.append(bool(original and swapped and swapped!=original))
            dif.append(bool(original and swapped and form(a,original,t[a][-1]) and form(a,swapped,t[b][-1])))
    return dict(groups=len(pairs)//2,rows=n,correct_position=sum(match),routed=sum(routed),stats=stats,
        donor=dict(own=sum(r0),after=sum(r1),follows=sum(r2),changes=sum(r3),correct_switch=sum(dif)),
        examples=examples)
ar_o=ar(1573,'panel')['o']
def intrinsic():
    prev=ar('946c','choice');pos=prev['test'];a=ar(1579,'raw');tr=ar('915b','contrasts')['triples']
    assert np.array_equal(a['pos'],pos)
    v=ar(1100,'dev');dev=ar(1100,'dev_audit')
    b=ar(1355,'boundaries');o=b['o'];i=pos[tr]
    gold=prev['gold'][tr];doc=b['doc'][np.searchsorted(o,i,side='right')-1]
    fam=dev['family'][i];spell=dev['surface'][i]
    ok=(gold.min(1)>=0)&(gold[:,0]==gold[:,1])&(gold[:,0]!=gold[:,2])&(fam[:,0]>=0)
    ok&=(doc[:,0]!=doc[:,1])&(doc[:,0]!=doc[:,2])&(doc[:,1]!=doc[:,2])
    ok&=(spell[:,0]>1)&(v['pw'][i[:,0]].max(1)>0)
    for x in [fam,spell,v['mark'][i],v['p'][i],v['pw'][i]]:
        ok&=(x==x[:,:1]).reshape(len(i),-1).all(1)
    positions=tr[ok];first,second,third=positions.T
    group,ind,n=np.unique(spell[ok,0],return_inverse=True,return_counts=True)
    ind=ind.ravel()
    def mean(x):return np.bincount(ind,weights=x)/n
    names=['raw']+['stage'+str(i)for i in range(9)];rates=[];delta=[];ties=[]
    for name in names:
        guard()
        z=ar(1579,name)['values']
        if name=='stage8':
            assert np.max(abs(z-ar(1107,'dev')['X'][pos,201:297]))<1.e-5
        m=np.einsum('ij,ij->i',z[first],z[second]-z[third])
        delta.append(mean(m));ties.append((abs(m)<=1.e-6).sum())
        rates.append(mean(np.where(abs(m)<=1.e-6,.5,m>0)))
    rates=np.array(rates);delta=np.array(delta)
    rng=np.random.default_rng(1581)
    boot=rng.integers(len(n),size=(5000,len(n)))
    def summary(sel):
        v=rates[sel].mean(0) if isinstance(sel,list) else rates[sel]
        return np.quantile(v[boot].mean(1),[.025,.975])
    trial=[]
    for k in [0,1,8]:
        guard()
        pack=ar(1582,'compare'+str(k))
        def order(z):
            m=np.einsum('ij,ij->i',z[first],z[second]-z[third])
            return np.where(abs(m)<=1.e-6,.5,m>0)
        archive=order(ar(1579,'stage'+str(k))['values'])
        vote=[order(z)for z in pack['values'].transpose(1,0,2)]
        scores=np.array([mean(v)for v in vote])
        pairs=pack['information'][np.unique(positions)]
        trial.append(dict(step=k,means=pairs.mean(0,dtype='d'),rate=scores.mean(1),
            micro=np.mean(vote,1),changes=(archive!=vote[0]).sum(),
            residual_vs_archived95=np.quantile((scores[1]-mean(archive))[boot].mean(1),[.025,.975])))
    return dict(comparison=trial,protocol=ob(1582,'protocol'),triples=len(first),all_triples=len(tr),sites=len(np.unique(positions)),spellings=len(n),
        families=len(np.unique(fam[ok])),docs=len(np.unique(doc[ok])),names=names,hits=rates.mean(1),
        micro=rates@n/n.sum(),cosine_advantage=delta.mean(1),ties=ties,
        final95=summary(-1),first95=summary(2),first_to_final95=np.quantile((rates[-1]-rates[2])[boot].mean(1),[.025,.975]),
        final_margin95=np.quantile(delta[-1][boot].mean(1),[.025,.975]),
        final_margin_minus_raw95=np.quantile((delta[-1]-delta[0])[boot].mean(1),[.025,.975]),
        improved=(rates[-1]>rates[1]).sum(),unchanged=(rates[-1]==rates[1]).sum(),
        deteriorated=(rates[-1]<rates[1]).sum(),final_minus_raw95=np.quantile((rates[-1]-rates[0])[boot].mean(1),[.025,.975]),
        final_minus_initial95=np.quantile((rates[-1]-rates[1])[boot].mean(1),[.025,.975]),
        final_minus_four95=np.quantile((rates[-1]-rates[5])[boot].mean(1),[.025,.975]))
def grammar():
    r=ob(1580,'regression');q=ob(1563,'output')['original']
    assert len(r)==len(q)==2363 and r==q
    src=ob(1556,'source')
    nat=np.array([info[0]<0 for info in ob(1556,'labels')])
    assert nat.sum()==2107
    new=[i for i in range(len(r))if q[i]!=r[i]]
    return dict(forms=ob(1580,'forms'),changes=len(new),lost=sum(q[i]==' '.join(src[i])for i in new),
        gained=sum(r[i]==' '.join(src[i])for i in new),correct=sum(t==' '.join(x)for x,t in zip(src,r)),
        produced=sum(bool(t)for t in r),nat_correct=sum(r[i]==' '.join(src[i])for i in np.flatnonzero(nat)),examples=[(src[i],q[i],r[i])for i in new])
def source_check():
    p=ar(1576,'partition');fit=ar(1576,'readout');bank=ar(1571,'bank')
    assert not set(p['doc']) & set(ar(1355,'boundaries')['doc'])
    for k in range(5):
        assert not set(p['doc'][p['fold']==k])&set(p['doc'][p['fold']!=k])
    assert np.array_equal(np.bincount(p['training'],minlength=len(fit['cnt'])),fit['cnt'])
    assert (bank['mass']-fit['gloss']-fit['cnt']).min()>=0
    assert np.sum(bank['mass']-fit['gloss']-fit['cnt'])==491
    assert np.array_equal(bank['o'],fit['o']) and np.array_equal(bank['valid'],fit['valid'])
    # New text composition check restricted to the tokenized V1087 training pool.
    x=ar(1087,'train');words=ob(900,'keys')['vocab'];v={w:i for i,w in enumerate(words)}
    corpus={tuple(x['x'][l:r])for l,r in zip(x['o'],x['o'][1:]) if 5<=r-l<=8}
    test=ob(1572,'source')
    hits=sum(tuple(v.get(w,-1)for w in s)in corpus for s in test)
    q0=ar(1574,'natural');q1=ar(1577,'natural')
    assert all(np.array_equal(q0[k],q1[k])for k in ('group','donor'))
    moved={}
    gold=ar('946c','choice')
    for k in ['full','alternative']:
        a0=q0[k][:,0];a1=q1[k][:,0]
        keep=a0!=a1
        assert (a1[keep]>=0).all() and (a0[keep]>=0).all()
        assert ((bank['mass']-fit['gloss']-fit['cnt'])[a0[keep]]>0).all()
        moved[k]=[int(keep.sum()),int(keep[gold['test']].sum())]
    m=ob(1576,'fit')
    m.update(frequency_changes=moved,exact_train=hits,sign_agreement=bool(np.array_equal(ar(1571,'bank')['sign'],
      np.isin(ar(1571,'audit')['cat'],[1,2,9,13,17,18,24]).astype(int)-np.isin(ar(1571,'audit')['cat'],[0,5,6,7,8,19,23]).astype(int))))
    assert m['sign_agreement']
    return m

summary=dict(diagnostic=identical(),support=verify_bank(),natural=natural(1574),weighted=natural(1577),
    authored=authored(1574),second=authored(1577),fixed=authored(1574,True),fixed_second=authored(1577,True),
    intrinsic=intrinsic(),grammar=grammar(),source=source_check())
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==13
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
