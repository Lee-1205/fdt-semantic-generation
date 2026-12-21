"""V1593. Re-score only saved packets and outputs. No forward calls."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    # Only a readback of completed outputs. Retain 1.5 GiB above the user's
    # 100 GiB floor, plus a hard limit of 1 MiB for three evidence files.
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>101*2**30+513*2**20
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_CONTEXT_OUTPUT_20261221_evidence')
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
checks={};seen={}
for i in range(1589,1592):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    assert not any(k.endswith(('labels.json','scoring.json','output.json')) for k in p['files'])
    if i in (1590,1591):assert not any(k.endswith(('source.json','rows.npz')) for k in p['files'])
    if i==1591:assert not any(k.endswith(('split.npz','_audit.npz','states.npz','analysis.npz')) for k in p['files'])
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))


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
                delta_doc95_freq=ci(0),delta_doc95_sides=ci(ref),delta_doc95_rotate=ci(rotate),delta_doc95_kc=ci(1),delta_doc95_pooled=ci(2),flip=((pred[:,col]!=pred[:,0])&sel).sum(),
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
    main=names.index('alternative_gate' if version==1574 else 'alternative_neighbor')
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

summary=dict(support=verify_bank(),natural=natural(1590),authored=authored(1590))
def attribution():
    pr=ar(1589,'prototype')
    a=ar(1571,'audit');b=ar(1571,'bank');h=a['h'];isalt=b['valid']
    u=ar(1576,'partition');train=ar(1087,'train');j=a['train']
    origins=train['src'][j]==0
    pos=train['at'][j[origins]];t=a['target'][origins]
    keep=ar(1100,'fit_audit')['family'][pos]==a['f'][t]
    assert np.array_equal(pos[keep],u['positions']) and np.array_equal(t[keep],u['training'])
    assert np.array_equal(pr['count'],np.bincount(t[keep],minlength=len(h)))
    assert np.array_equal(np.bincount(t[keep],minlength=len(h)),ar(1576,'readout')['cnt'])
    live=pr['neighbor'].any(1)
    words=ob(1096,'roots');tr=ob(1572,'labels');src=ob(1572,'source')
    o=b['o'];size=np.bincount(np.repeat(np.arange(len(o)-1),np.diff(o)),weights=isalt)
    stats={}
    for task in ['natural','inspect']:
        new=ar(1590,task);ref=ar(1574,task)
        g=new['group']
        assert np.array_equal(g,ref['group'])
        donor=ref['donor']
        assert np.array_equal(g,g[donor])
        if task=='natural':assert np.array_equal(donor,new['donor'])
        for k in ('full','alternative'):
            assert np.array_equal(new[k][:,0],ref[k][:,0])
            assert np.array_equal(new[k][:,5],new[k][donor,4])
    labels=[];detail=[];tally=Counter()
    for i,(key,sense,neg,site,y)in enumerate(tr):
        group=g[i];assert group>=0
        ix=np.arange(o[group],o[group+1]);ix=ix[isalt[ix]]
        possible=np.array([words[a['other'][v]] in y for v in ix])
        assert possible.any()
        assert all(words[f]==src[i][site] for f in a['f'][ix])
        label='no_candidate_vector' if not live[ix].any() else 'target_empty' if not live[ix[possible]].any() else 'supported'
        if label=='no_candidate_vector':assert new['alternative'][i,0]==new['alternative'][i,4]
        labels.append(label)
        if not neg:detail.append(dict(word=src[i][site],targets=y,choices=len(ix),with_evidence=live[ix].sum(),status=label))
        tally[label]+=1
    q=summary['authored']['examples'];assert len(q)==len(labels)
    stats['by_support']={name:dict(n=n,hits=sum(r['match'] for r,l in zip(q,labels)if l==name))for name,n in tally.items()}
    stats['examples']=detail
    stats['inventory']=dict(all=len(h),alt=isalt.sum(),empty=(~live).sum(),empty_alt=(isalt&~live).sum(),
        natural_direct=(pr['count']>0).sum(),via_synonym=(live&(pr['count']==0)).sum())
    # Semantic errors vs inability to realize a chosen word in this grammar.
    stats['realizer']=dict(emitted=sum(s['emitted'] for s in summary['authored']['stats'].values()),
        consistent=sum(s['consistent'] for s in summary['authored']['stats'].values()))
    rows=ob(1591,'output')
    stats['interventions']=dict(n=len(rows['direct']),removed_object=sum(bool(x)for x in rows['object_removed']),
        removed_verb=sum(bool(x)for x in rows['verb_removed']))
    assert len(rows['direct'])==len(rows['object_removed'])==len(rows['verb_removed'])==len(rows['negate'])
    return stats
summary['diagnosis']=attribution()
def polarity():
    # Encodings with the same intended concept and flipped negation differ
    # at the input. Compare to editing only the polarity bit after encoding.
    labels=ob(1572,'labels')
    groups={(w,s,p):j for j,(w,s,p,*_)in enumerate(labels)}
    positive=np.asarray([groups[k,s,0]for k in range(20) for s in range(2)])
    negative=np.asarray([groups[k,s,1]for k in range(20) for s in range(2)])
    bank=ar(1590,'inspect')
    d=ob(1591,'output')
    out={}
    for q,name in enumerate(ob(1590,'protocol')['variants']):
        i=positive+q*80;j=negative+q*80
        neg=all(d['direct'][k] is None or ' did not ' in d['direct'][k] for k in j)
        pos=all(d['direct'][k] is None or ' did not ' not in d['direct'][k] for k in i)
        assert pos and neg
        both=sum(bool(d['direct'][a] and d['direct'][b])for a,b in zip(i,j))
        same=sum(bool(d['direct'][a] and d['direct'][b] and d['negate'][a]==d['direct'][b]
                      and d['negate'][b]==d['direct'][a])for a,b in zip(i,j))
        counts=dict(both_emitted=both,both_edit_match=same)
        if q:
            sel=bank['alternative' if q>8 else 'full'][:,(q-1)%8]
            counts['label_swaps']=(sel[positive]!=sel[negative]).sum()
        out[name]=counts
    return out
summary['polarity']=polarity()
summary['evidence']={str(k).replace(chr(92),'/'):v for k,v in extra.items()}
summary['bytes']=sum(p.stat().st_size for i in range(1589,1592)for p in art(i).rglob('*') if p.is_file())
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==3
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),reviewed=len(extra),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
