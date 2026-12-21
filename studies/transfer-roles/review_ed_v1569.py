"""V1569. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_TRANSFER_ROLES_20261221_evidence')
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
for i in range(1549,1569):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i!=1564:assert not any(k.endswith(('labels.json','scoring.json','output.json')) for k in p['files'])
    if i in (1555,1559,1562,1563,1565,1566,1567,1568):assert not any(k.endswith(('source.json','rows.npz')) for k in p['files'])
    if i in (1555,1559,1562,1563):assert not any(k.endswith(('split.npz','_audit.npz','states.npz','analysis.npz')) for k in p['files'])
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
    new=ar(1567,'contrast');train=ar(1100,'fit')
    used=new['used'];j=p['fit'][used]
    assert len(set(new['groups'][used]))==392 and len(j)==len(set(j))
    gt=ar(900,'split')['labels'][j]
    for group in np.unique(new['groups'][used]):
        sel=(new['groups'][used]==group);ix=j[sel]
        assert len(set(p['f'][used[sel]]))==1
        assert all(len(set(t[ix]))==1 for t in (tr['family'],tr['surface'],train['mark']))
        assert all(np.isin(gt[sel],bucket).any() for bucket in labels)
    out=np.column_stack([p['score'],new['score']]).astype('d')
    parts=ar(1568,'components')['parts'];base=parts.sum(1)
    assert abs(out[:,2]-base).max()<2e-6
    out[:,2]=base
    out=np.column_stack([out,base-.5*parts[:,1],base-parts[:,1],parts[:,2:].sum(1)])
    allstats=[];general=[]
    for side in [0,1]:
        rows=[u for val in groups.values()for u,_ in val[side]]
        assert len(rows)==len(set(rows))
        general.append(len(rows))
        allstats.append(((out[rows]>0)==bool(side)).mean(0))
    allstats=np.array(allstats)
    assert np.allclose(out[:,5],.5*(out[:,4]+out[:,1]),atol=2e-6)
    assert np.allclose(out[:,6],.5*(out[:,5]+out[:,0]),atol=2e-6)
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
        assert np.max(abs(diff[:,0]))<1e-6 and np.max(abs(diff[:,[7,8,9]]-diff[:,2:3]))<1e-6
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
        return dict(groups=len(ar),rank_delta_ctx95=interval(rank),both_delta_ctx95=interval(vals[:,1,:]),both_delta_joint95=interval(vals[:,1,:],2),spellings=len(u),group_mean=ar.mean(0),spelling_mean=vals.mean(0),
                    spelling_rank95=np.quantile(sample,[.025,.975],axis=0),signed_minus_ctx95=np.quantile(sample[:,3]-sample[:,1],[.025,.975]))
    return dict(examples=diag,cols=h['columns']+ob(1567,'contract')['columns']+['halfprior','noaddprior','noaddstatic'],replay=ob(1568,'contract')['replay_error'],rows=['ranking','both','balanced','margin','same_side'],general_n=general,general_acc=allstats,general_balanced=allstats.mean(0),contrast_fit=ob(1567,'contract')['training'],sites=len(sites),docs=len(seen_doc),pairs=pairs,folds=h['folds'],
        all=aggregate(np.ones(count,bool)),more=aggregate(np.array(strong)))
def usage():
    q=ar(1565,'probe');y=ob(1564,'labels');x=ob(1563,'output')['original'];m=ob(1556,'labels')
    assert sorted(sum(y.values(),[]))==[i for i,(r,l)in enumerate(zip(x,m))if r and l[0]<0 and 'gave'in r.split()]
    assert not np.intersect1d(q['head'],q['training_roots']).size
    ids=np.isin(q['i'],y['goods']+y['event'])
    assert np.all(q['matches'][ids]==1)and ids.sum()==97
    truth=np.isin(q['i'][ids],y['goods']);k=q['head'][ids];scores=q['score'][ids]
    assert not set(k[truth])&set(k[~truth])
    hit=(scores>0)==truth[:,None]
    return dict(protocol=ob(1565,'summary'),heads=len(set(k)),correct=hit.sum(0),
       macro=np.mean([hit[k==r].mean(0)for r in set(k)],0),
       goods=hit[truth].sum(0),events=hit[~truth].sum(0),sizes=[len(y[a])for a in ['goods','event','ambiguous']])
summary=dict(identical=identical(),gave=usage())
def panel(i):
    src=ob(i,'source');info=ob(i,'labels');ref=[' '.join(r).lower().removesuffix(' .') for r in src]
    first=i==1549
    ann=ar(1554 if first else 1558,'analysis')
    packet=ar(1554 if first else 1558,'packet');r=packet['roles']
    early=ob(1555 if first else 1559,'output');out=early if first else ob(1563,'output')
    initial=early['intact'];orig=out['intact' if first else 'original']
    table={tuple(c):k for k,c in enumerate(info) if c[0]>=0}
    assert len(table)==(1728 if first else 256)
    full=0;partial=0;both=0;amount=0;date=0
    assert early['permute']==initial
    if first:assert ob(1563,'regression')==orig
    styles=Counter()
    for c,k in table.items():
        person,v,rev,neg,*_,style=c;styles[style]+=1
        def at(d,val):
            t=list(c);t[d]=val;return table[tuple(t)]
        assert orig[k]==ref[k]
        assert out['negative' if first else 'flip'][k]==ref[at(3,1-neg)]
        assert packet['style'][k,0]==(v%2==0)
        complete=style!=('implicit'if first else 2)
        opposite=out['swap' if first else 'reverse'][k]
        if complete:
            assert opposite==ref[at(2,1-rev)]
            assert np.array_equal(r[k,3:5],r[at(2,1-rev),3:5][::-1])
            if style!='double':
                assert np.array_equal(r[k,3:5],r[at(1,v^1),3:5])
                act=list(c);act[-1]='ordinary' if first else 0
                assert np.array_equal(r[k,3:5],r[table[tuple(act)],3:5])
                both+=1
            full+=1
        else:
            assert not opposite and not r[k,4-int(packet['style'][k,0])].any()
            partial+=1
        if first:
            assert not out['erase_verb'][k] and not out['erase_speaker'][k]
            assert (not out['erase_name_source'][k])==(person==5)
            assert out['erase_time'][k]==ref[k].rsplit(' ',1)[0]
            assert out['change_amount'][k]==ref[at(4,info[k-1][4])]
            assert out['change_time'][k]==ref[at(5,info[k-1][5])]
            amount+=c[4]!=info[k-1][4];date+=c[5]!=info[k-1][5]
            reduced=re.sub(r' (from|to) [a-z]+(?= )','',ref[k]) if style.startswith('passive')else ref[at(6,'implicit')]
            assert out['remove_other'][k]==reduced
        else:assert not out['delete'][k]
    vocab=ob(1096,'roots');d=ob(i,'contract')
    verbs=[a[0]for a in d['predicates' if first else 'roots']]
    indices=np.array([vocab.index(v)for v in verbs]);z=ar(1552,'channels')
    P=ar(1528,'vectors');sub=z['active'];channels={}
    for j in range(4):
        idx=[k for c,k in table.items() if c[1]==j]
        assert np.allclose(ann['pred'][idx],P['prior'][indices[j]])
        assert np.allclose(ann['topic'][idx],z['prior'][indices[j]])
    for name,vec in [('prior',P['prior']),('lex',P['lexical']),('objects',z['prior']),('random',z['random'])]:
        channels[name]=vec[indices]@vec[indices].T
    if np.isin(indices,sub).all():
        s=[list(sub).index(v)for v in indices]
        channels['sparse']=z['sparse'][np.ix_(s,s)]
    j=np.arange(4)
    margin={name:x[j,j^1]-x[j,j^3] for name,x in channels.items()}
    result=dict(rows=len(table),styles=dict(styles),initial=sum(initial[k]==ref[k]for k in table.values()),
        full=full,implicit=partial,matched_roles=both,negated=len(table),swap=full,restored=len(table),verbs=verbs,
        from_to=ar(1551,'profiles')['ways'][indices],margins=margin)
    if first:
        links=ar(1550,'links')
        assert len(links['select'])==len(table)
        result.update(changed_amount=amount,changed_time=date,erased_name=out['erase_name_source'].count(None),selected=links['select'].sum())
    else:
        old=ob(1562,'output');nat=[j for j,c in enumerate(info)if c[0]<0]
        assert len(nat)==2107 and not any(out['delete'])
        assert out['independent']==[orig[j]for j in ar(1561,'packet')['valid'].nonzero()[0]]
        def evaluate(r):
            return dict(exact=sum(r[j]==ref[j]for j in nat),missing=sum(not r[j]for j in nat),wrong=sum(bool(r[j])and r[j]!=ref[j]for j in nat))
        def count(r,terms):return sum(bool(r[j]) and r[j].split()[0] in terms for j in nat)
        terms='me him them us'.split()
        result.update(natural=dict(initial=evaluate(initial),expanded=evaluate(old['original']),final=evaluate(orig),
             reversed=sum(bool(out['reverse'][j])for j in nat),old_bad_start=count(old['reverse'],terms),new_bad_start=count(out['reverse'],terms),
             generated_by_verb=dict(Counter(w for j in nat if orig[j] for w in orig[j].split() if w in d['filter_words']))))
    return result
def lexicon():
    base=ar(1560,'comparison');idx=np.arange(len(base['lex']))
    a=base['lex_score']>.70
    old=a&(base['lex_gap']>.02)
    both=old|(a&(base['source_score']>.70)&(base['source_gap']>.02)&(base['lex']==base['source']))
    names=ar(1553,'names');j=ob(1553,'keys').index('emily');h=ob(1096,'roots').index('alice')
    return dict(old=old.sum(),new=both.sum(),wrong_old=(idx[old]!=base['lex'][old]).sum(),
       wrong_new=(idx[both]!=base['lex'][both]).sum(),alice=[base[k+'_gap'][h]for k in ['lex','source']],
       names=ob(1553,'report'),emily=names['support'][j],similarity=names['left'][j]@names['right'][j])
summary.update(main=panel(1549),extra=panel(1556),vocab=lexicon(),learning=ob(1551,'report'),channels=ob(1552,'report'))
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==20
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
