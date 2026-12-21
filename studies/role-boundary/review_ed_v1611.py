"""Independent evaluation using stored outputs only."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1605 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<45 and shutil.disk_usage('.').free>82*2**30+513*2**20
A=Path('research/artifacts')
E=Path('../outputs/FDT_ROLE_BOUNDARY_20261221_evidence/')
def art(i):return A/('ed_v%s_dec17'%i)
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(f.read_text('utf-8-sig'))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
extra={}
def path(i,n):
    p=art(i)/n
    if p not in extra:extra[p]=sha(p)
    return p
def ar(i,n):return dict(np.load(path(i,n+'.npz'),allow_pickle=False))
def ob(i,n):return read(path(i,n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    guard()
    assert sum(p.stat().st_size for p in E.iterdir())+len(b.encode('utf8')) < 2**20
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
def natural(version):
    col,ref,rotate=4,1,5
    data=ob(900,'scoring')['test'];b=ar(1355,'boundaries');prev=ar('946c','choice')
    assert len(data)==len(b['o'])-1 and not set(b['doc'])&set(ar(1354,'boundaries')['doc'])
    lab={b['o'][i]+r:y for i,(_,tags,d,_)in enumerate(data) for r,y in tags}
    assert len(lab)==len(prev['test'])==28375 and set(lab)==set(prev['test'])
    use=np.array([lab[j]<26 for j in prev['test']])
    p=prev['test'][use];gold=prev['gold'][use];doc=b['doc'][np.searchsorted(b['o'],p,side='right')-1]
    assert len(p)==12960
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
                delta_doc95_freq=ci(0),delta_doc95_gate=ci(ref),delta_doc95_rotate=ci(rotate),delta_doc95_perm=ci(6),delta_doc95_def=ci(2),flip=((pred[:,col]!=pred[:,0])&sel).sum(),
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

def authored(version):
    s=ob(1572,'source');t=ob(1572,'labels');d=ob(version+1,'output')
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
    main=names.index('alternative_augmented')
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
    same=exchange['out']==p['alternative'][y,col]
    for field in ['style','scope','detail','names']:
        assert np.array_equal(pk[field][offset:],pk[field][x])
    assert np.array_equal(np.delete(pk['roles'][offset:],6,axis=1),np.delete(pk['roles'][x],6,axis=1))
    vv=ar(1571,'bank')['out'][exchange['out']].copy();vv[exchange['out']<0]=0
    assert np.array_equal(pk['roles'][offset:,6],vv)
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
        donor_choice_consistent=int(same.sum()),donors=len(x))
ar_o=ar(1573,'panel')['o']


report=dict(support=ob(1594,'support'),natural=natural(1595),authored=authored(1595))
write('lexical',dict(aggregates=report,inputs={str(k):x for k,x in extra.items()},review=sha(__file__)))
print(report['natural']['full']['all'])
print(report['natural']['full']['paired'])
print({k:int(v['correct']) for k,v in report['authored']['stats'].items()})
