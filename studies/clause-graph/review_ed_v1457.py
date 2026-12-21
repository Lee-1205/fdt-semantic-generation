"""V1457. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_CLAUSE_GRAPH_20261221_evidence')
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
for i in range(1408,1457):
    if i==1427:continue
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    if i in (1417,1419,1426):
        assert f['status']=='STOPPED' and f['exit']['all_owned_processes_gone']
        checks[i]=dict(plan=sha(art(i)/'proposal.json'),stopped=True,gone=True)
        continue
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i in (1418,1422,1423,1425,1428,1429,1430,1431,1432,1433,1435,1436,1437,1439,1440,1441,1442,1444,1445,1446,1447,1448,1449,1450,1452,1453,1454,1455,1456):
        assert not any('reference.json' in k for k in p['files'])
    if i in (1423,1429,1431,1433,1437,1440,1442,1446,1448,1450,1454,1456):
        assert not any(k.endswith(('source.json','words.json','_audit.npz','_inspect.npz','_routing.npz'))for k in p['files'])
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))


from functools import lru_cache
spec=[('det','amod','nummod','compound','nmod:poss'),('aux','advmod','obl:unmarked','compound:prt'),('det','amod','nummod','compound','nmod:poss')]
keys=[None]*3+[(t,r,b)for t,labels in enumerate(spec)for r in labels for b in [-1,1]]
def normalize(x):return 'not'if x in ("n't","n\u2019t")else x
@lru_cache
def panel(name):
    marks=Counter();examples=[]
    split='dev'if name=='dev'else 'train'
    data=Path('research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-'+split+'.conllu')
    assert sha(data)==('de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12' if split=='dev'else '6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c')
    p,t=(1093,'dev_') if split=='dev'else (1121,'')
    docs=ob(p,t+'docs');words=ob(p,t+'words')
    rows=[];ofs=[0];gold=[];W=[]
    for block in data.read_text(encoding='utf8').split('\n\n'):
        s=len(rows)
        if s==len(words):break
        if not block.strip():continue
        doc=re.search('^# sent_id = (.+)$',block,re.M)[1].rsplit('-',1)[0]
        b=[r.split('\t')for r in block.splitlines()if r.split('\t')[0].isdigit()]
        if doc!=docs[s] or [r[1]for r in b]!=words[s]:continue
        if s%128==0:guard()
        rows.append(b);o=ofs[-1];ofs.append(o+len(b));W.extend([r[1].lower()for r in b])
        for j,r in enumerate(b):
            if r[3]!='VERB':continue
            a,c=([o+i for i,q in enumerate(b)if q[6]==r[0]and q[7]==rel]for rel in ['nsubj','obj'])
            if len(a)==len(c)==1:gold.append([s,a[0],o+j,c[0]])
    assert len(rows)==len(words) and np.array_equal(gold,ar(1124,name)['h'])
    nsen=Counter(g[0]for g in gold)

    refs=[]
    for g in gold:
        s,a,v,c=g;o=ofs[s];b=rows[s];core=g[1:]
        ref={u:t for t,u in enumerate(core)}
        for j,row in enumerate(b):
            at=o+j;head=int(row[6])-1+o
            if at in core or head not in core:continue
            key=core.index(head),row[7],1 if at>head else -1
            if key in keys:ref[at]=keys.index(key)
        scope=sorted(ref)
        expected=[W[u]for u in scope]
        whole=nsen[s]==1 and a<v<c and scope==[o+j for j,r in enumerate(b)if r[3]!='PUNCT']

        # Define a complete bounded post-object adjunct from annotated arcs.
        end=o+len(b);d=c+1;ext=[];role=0
        if a<v<c and d<end and b[d-o][4]in ('IN','TO') and b[d-o][7]=='case':
            j=int(b[d-o][6])-1+o
            if j in (d+1,d+2) and j<end and b[j-o][4]in ('NN','NNP','NNPS','NNS','PRP'):
                r=b[j-o];h=int(r[6])-1+o
                if h in (v,c) and r[7].split(':')[0]in ('obl','nmod') and (j==d+1 or b[d-o+1][4]=='DT' and b[d-o+1][7]=='det' and int(b[d-o+1][6])==j-o+1):
                    ext=list(range(d,j+1));role=1 if h==v else 2
        refs.append((g,ref,scope,expected,whole,len(b),ext,role,[W[w]for w in ext]))
    return refs,docs,ofs,rows,W



def web(n,version):
    refs,docs,o,rows,W=panel(n)
    train=set(ob(1093,'train_docs'))
    assert not set(docs)&train
    # Match an annotated marker, its parent, its embedded predicate and both subjects.
    arcs={};qualified=set();links=set();all_ccomp=0
    refmap={g[2]:(g[1],g[3])for g,*_ in refs}
    for s,b in enumerate(rows):
        start=o[s]
        for k,r in enumerate(b):
            if r[7]=='ccomp':all_ccomp+=1
            v=int(r[6])-1
            if not (k>0 and v>k and b[v][7]=='ccomp' and int(b[v][6])==k):continue
            if r[7]not in ('mark','advmod'):continue
            arcs[start+k]=start+v
            if v+start in refmap:
                qualified.add(start+k)
                for i,y in enumerate(b):
                    if y[7]=='nsubj' and int(y[6])==k:
                        l,rr=refmap[v+start]
                        links.add((start+i,start+k-1,start+k,l,v+start,rr))
    a=ar(version-1,n+'_inspect');rt=ar(1397,n+'_routing');h=a['h'].copy()
    h[:,0]=rt['rows'][h[:,0]]
    assert np.array_equal(o,rt['o']) and ar(version-1,n+'_topology')['active'].all()
    d=ob(version,n)
    if version==1448:assert d['normal']==ob(1433,n)['normal']
    idx={tuple(g):j for j,g in enumerate(h)}
    assert len(idx)==len(h)==len(d['normal'])
    observed={tuple(a['rows'][j])+tuple(h[j,1:])for j in np.flatnonzero(a['selected'][:,0])}
    # Single-event projections, deliberately distinct from V1406 combined adjunct metric.
    counters=Counter()
    for g,att,scope,words,whole,*_ in refs:
        j=idx.get(tuple(g))
        if j is None:continue
        counters['triple']+=1
        expected=list(map(normalize,words))
        for mode in ('unlinked','local','normal'):
            output=(obase[n][j] if mode=='unlinked' else d[mode][j]) or ''
            counters[mode]+=int(list(map(normalize,output.split()))==expected)
    counts=Counter();enabled=set(a['ix'][a['logits'][:,0]>0])
    by=defaultdict(list)
    for j,row in enumerate(h):by[row[0]].append(j)
    for s,block in enumerate(rows):
        gold=[normalize(t[1].lower())for t in block if t[3]!='PUNCT']
        if not gold:continue
        counts['nonempty']+=1
        if len(by[s])!=1:continue
        counts['single']+=1
        j=by[s][0]
        for m,y in [('v1416',oprev[n][j]),('current',d['normal'][j])]:
            counts[m]+=int(list(map(normalize,(y or '').split()))==gold)
    readers=[j for j in np.flatnonzero(a['selected'][:,0]) if tuple(a['rows'][j])+tuple(h[j,1:]) in links]
    linked=[j for j in readers if d['normal'][j]]
    strict=0
    for j in linked:
        b=int(a['rows'][j,0]);end=int(h[j,3])+1
        strict+=list(map(normalize,d['normal'][j].split()))==list(map(normalize,W[b:end]))
    return dict(correct_link_readable=len(linked),speaker_to_object_surface=strict,documents=len(set(docs)),sentences=len(rows),events=len(refs),core_text=counters,single_output=counts,
        ccomp=all_ccomp,immediate_markers=len(arcs),candidate_coverage=len(set(a['ix'])&set(arcs)),
        positive=len(enabled),positive_gold=len(enabled&set(arcs)),with_child_svo=len(qualified),
        links_gold=len(links),links_predicted=len(observed),links_true=len(observed&links),linked_with_output=sum(bool(d['normal'][j])for j in np.flatnonzero(a['selected'][:,0])))
obase={n:ob(1406,n)['plain']['out']for n in ('dev','transfer')}
oprev={n:ob(1416,n)['normal'] for n in ('dev','transfer')}
web_result={str(i):{n:web(n,i)for n in obase}for i in (1448,1450,1456)}

def words(seq):return ' '.join(normalize(w.lower()) for w in seq[:-1])
def scope_scores():
    ref=ob(1411,'reference');x=ob(1411,'source');o=np.r_[0,np.cumsum(list(map(len,x)))]
    z={}
    for i,h in [(1414,ar(1412,'scope_trusted_audit')), (1416,ar(1415,'scope_audit')),(1423,ar(1422,'scope_inspect'))]:
        key='local' if i==1423 else 'normal'
        y=ob(i,'scope')[key];c=Counter()
        for row,q in enumerate(ref):
            idx=np.where(np.all(h['h'][:,1:]==o[row]+q['head'],axis=1))[0]
            c['position']+=len(idx)==1
            c['fragment']+=len(idx)==1 and y[idx[0]]==q['expected']
            c['one_event_full']+=len(idx)==1 and ob(i,'scope')['normal'][idx[0]]==words(x[row])
        z[i]=c
    return z
def long_probe():
    x=ob(1420,'source');refs=ob(1420,'reference');r=ar(1418,'probe_routing');o=r['o']
    h=ar(1418,'probe_trusted_audit')['h'];sid=r['rows'][h[:,0]];d=ob(1423,'probe')
    act=ar(1422,'probe_parent')['enabled']
    for j,ref in enumerate(refs):assert (h[sid==j,1:]-o[j]).tolist()==ref['events']
    assert sum(map(len,x))==10533
    def grouped(arm):
        by=defaultdict(list);events=[]
        for ids,text in d[arm]:
            assert len(set(sid[ids]))==1
            by[int(sid[ids[0]])].append(text);events+=ids
        assert sorted(events)==list(range(len(h)))
        return by
    totals={};counts=defaultdict(Counter)
    for arm in ['old_chains','chains']:
        by=grouped(arm);right=0
        for j,ref in enumerate(refs):
            success=by[j]==[words(x[j])]
            counts[ref['group']][arm]+=success
            if arm=='chains':counts[ref['group']]['rows']+=1
            right+=success
        totals[arm]=right
    # Compare only matched intervention paths.
    enabled=np.flatnonzero(act);changes=0
    for j in np.flatnonzero(~act):
        assert d['normal'][j]==d['swap_reporter'][j]==d['no_reporter'][j]
    for j,prev in zip(enabled,np.roll(enabled,1)):
        line=x[sid[j]].copy()
        changes+=line[0]!=x[sid[prev]][0]
        line[0]=x[sid[prev]][0]
        assert d['swap_reporter'][j]==words(line) and d['no_reporter'][j] is None
    edges=ar(1418,'probe_edges')['nodes']
    positions=[(sid[j],h[j,3]+1-o[sid[j]])for j,k in edges]
    time=[x[s][k]for s,k in positions];other=time[-1:]+time[:-1]
    target=[row.copy() for row in x];changed=0
    for (s,k),t in zip(positions,other):
        assert target[s][k] in ('before','after')
        changed+=target[s][k]!=t
        target[s][k]=t
    shift=grouped('rotated');zero=grouped('no_time')
    marked=set(s for s,k in positions)
    for i in range(len(x)):
        assert shift[i]==[words(target[i])]
        assert zero[i]==([None] if i in marked else [words(x[i])])
    # Reconstruct from annotated event spans independent of predicted grammar.
    nums=[x[sid[k]][h[k,3]-1-o[sid[k]]]for j,k in edges]
    alt=nums[-1:]+nums[:-1]
    assert set(nums)=={'two','seven'}
    touched=set()
    for (j,k),n in zip(edges,alt):
        s=sid[j]
        a,b,c=h[j,1:]-o[s];p,q,r=h[k,1:]-o[s]
        seq=x[s][a:c+1];seq[0],seq[-1]=seq[-1],seq[0]
        assert ' '.join(seq).lower()==d['altered'][j]
        seq=x[s][p:r+1];seq[-2]=n
        assert ' '.join(seq).lower()==d['altered'][k]
        touched.update([j,k])
    # 'altered' uses the event reader before the separate parent and WH join.
    # Compare only positions where both unedited event branches agree.
    stable=[j for j in range(len(h))if j not in touched and d['prior'][j]==d['local'][j]]
    assert all(d['altered'][j]==d['prior'][j]for j in stable)
    return dict(scores=totals,groups=counts,heads=len(h),max_length=max(map(len,x)),stable_controls=len(stable),reporters=len(enabled),reporter_changes=changes,
                edges=len(edges),time_changes=changed,quantity_changes=sum(a!=b for a,b in zip(nums,alt)),object_swaps=len(edges))

def signed(data,enc,versions):
    x=ob(data,'source');refs=ob(data,'reference');o=ar(enc,'probe_routing')['o']
    n=len(set(map(tuple,x)))
    assert np.array_equal(o,np.r_[0,np.cumsum(list(map(len,x)))])
    assert len(set(map(tuple,x[:n])))==n
    result={}
    for reader,decoder,name in versions:
        a=ar(reader,name+'_inspect')
        active=ar(reader,name+'_topology')['active'] if reader>=1439 else np.ones(len(a['h']),bool)
        h=a['h'][active]
        rows=a['rows'][active];enabled=a['selected'][active,0]
        sid=np.searchsorted(o,h[:,2],side='right')-1
        assert np.all((o[sid,None]<=h[:,1:])&(h[:,1:]<o[sid+1,None]))
        d=ob(decoder,name)
        assert len(d['normal'])==len(h)
        mapping=defaultdict(list)
        for j,s in enumerate(sid):mapping[s].append(j)
        def out(r,arm='normal'):return [d[arm][j]for j in mapping[r]]
        hits=Counter();groups=defaultdict(list);evidence=[];crossed=defaultdict(list)
        for s,line in enumerate(x):
            r=refs[s];j=mapping[s]
            if s>=n:
                for arm in ('normal','affirm_matrix','affirm_child'):
                    assert out(s,arm)==out(r['original'],arm)
                hits['stable_repeat']+=1
                continue
            l,v,y=r['events'][0];k=l-1
            gold=words(line);correct=out(s)==[gold]
            hits['multiple']+=len(j)>1
            hits['rows']+=1;hits['exact']+=correct
            hits['condition_'+r['condition']]+=correct
            hits['child_triple']+=any((h[i,1:]-o[s]).tolist()==[l,v,y] for i in j)
            hits['exact_without_frequency_tie_break']+=('unique'in d and out(s,'unique')==[gold])
            hits['linked']+=any(enabled[i]for i in j)
            structural=len(j)==1 and enabled[j[0]] and (rows[j[0]]-o[s]).tolist()==[0,k-1,k] and (h[j[0],1:]-o[s]).tolist()==[l,v,y]
            hits['both_governors']+=int(structural)
            if not correct and len(evidence)<3:evidence.append(dict(row=s,gold=gold,predicted=out(s)))
            if data!=1424:
                groups[(line[0],r['condition'],line[l],r['root'])].append(correct and structural)
                crossed[(r['root'],r['condition'],line[-2],int(r['matrix_neg']),int(r['child_neg']))].append(correct and structural)
            if decoder<1431:continue
            for arm in ('affirm_matrix','affirm_child'):
                z=[w for u,w in enumerate(line)if w!='not' or (u>k)==(arm=='affirm_matrix')]
                hits[arm+'_exact']+=out(s,arm)==[words(z)]
                if z!=line:
                    hits[arm+'_edits']+=1
                    hits[arm+'_successful_edits']+=out(s,arm)==[words(z)] and correct
        if decoder>=1448:
            ix=np.flatnonzero(enabled)
            assert len(ix)==len(x) and np.array_equal(sid,np.arange(len(x)))
            assert all(y is None for y in d['no_reporter'])
            for j,b in zip(ix,np.roll(ix,1)):
                new=x[j].copy();new[0]=x[b][0]
                assert d['swap_reporter'][j]==words(new)
                if j<n:hits['changed_subject']+=new[0]!=x[j][0]
        if groups:
            assert all(len(vals)==4 for vals in groups.values())
            assert all(len(vals)==2 for vals in crossed.values())
            hits['all_four_signs']=sum(all(vals)for vals in groups.values())
            hits['both_orientations']=sum(all(vals)for vals in crossed.values())
        if 'unique'not in d:del hits['exact_without_frequency_tie_break']
        result[decoder]=dict(checked=hits,errors=evidence)
    return result
def series():
    return dict(controls=signed(1424,1425,[(1428,1429,'probe'),(1430,1431,'probe'),(1432,1433,'probe'),(1447,1448,'control'),(1449,1450,'control')]),
        first=signed(1434,1435,[(1436,1437,'probe'),(1439,1440,'probe'),(1441,1442,'probe'),(1449,1450,'transfer1')]),
        second=signed(1443,1444,[(1445,1446,'probe'),(1449,1450,'probe')]))

def nominal(reader):
    x=ob(1451,'source');q=ob(1451,'reference');o=ar(1452,'probe_routing')['o']
    a=ar(reader,'probe_inspect');take=ar(reader,'probe_topology')['active']
    h=a['h'][take];on=a['selected'][take,0];rows=a['rows'][take]
    owner=np.searchsorted(o,h[:,2],side='right')-1
    d=ob(reader+1,'probe')
    result=defaultdict(Counter);examples={};flags=Counter()
    for i,(t,r)in enumerate(zip(x,q)):
        ix=np.flatnonzero(owner==i)
        y=[d['normal'][j]for j in ix]
        gold=words(t);success=y==[gold]
        links=[j for j in ix if on[j]]
        event=[j for j in ix if (h[j,1:]-o[i]).tolist()==r['head']]
        ok=any(j in links and (rows[j]-o[i]).tolist()==[0,r['governor'],r['marker']]for j in event)
        for g in (r['group'],'all','modified' if r['qual']else 'plain'):
            c=result[g];c['n']+=1;c['text']+=success;c['structure']+=ok;c['joint']+=ok and success
            c['child']+=bool(event);c['attached']+=bool(links);c['empty']+=not any(y)
            c['extra']+=len(ix)>1
            c['too_few_negations']+=sum((v or '').split().count('not') for v in y)<r['child_neg']+r['main_neg']
            c['missing_qualifier']+=r['qual'] and not any('old'in(v or '').split()for v in y)
        for arm in ('affirm_matrix','affirm_child'):
            alt=words([w for j,w in enumerate(t) if w!='not' or (j>r['marker'])==(arm=='affirm_matrix')])
            result['all'][arm]+=([d[arm][j]for j in ix]==[alt])
        if not success or not ok:
            cause=('child' if not event else 'parent' if not ok else 'surface')
            flags[cause]+=1
            examples.setdefault(r['group']+'_'+cause,dict(i=i,expected=gold,output=y))
    return dict(scores=result,issues=flags,examples=examples)

guard()
summary=dict(web=web_result,scope=scope_scores(),composition=long_probe(),signed=series(),nominal={i:nominal(i-1) for i in (1454,1456)},
             graph={i:ob(i,'summary')for i in (1422,1428,1430,1432,1436,1439,1441,1445,1447,1449,1453,1455)},
             markers=ob(1438,'support'),fit=ob(1421,'fit'))
assert all(ob(1450,n)['normal']==ob(1456,n)['normal']for n in obase)
for i,j in [(1434,1432),(1443,1441),(1451,1449)]:
    # Verify that the registered panel builder pinned both policies before prediction.
    files=ob(i,'proposal')['files']
    for f in (j,j+1):
        assert any(p.endswith('check_ed_v%d.py'%f) for p in files)
for i,j in [(1436,1432),(1445,1441),(1453,1449)]:
    def code(k):
        return Path('scripts/check_ed_v%d.py'%k).read_text(encoding='utf8').split('def packet(')[-1].split('modal=int(modal.any(1).sum()),candidates=len(ix))')[0]
    assert code(i)==code(j)
for n in ('dev','transfer'):
    assert not set(panel(n)[1])&set(ob(1093,'train_docs'))
assert not set(panel('dev')[1]) & set(panel('transfer')[1])
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[1427],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
for v in [1437,1446,1454]:
    def decoder(v):
        text=Path('scripts/check_ed_v%d.py'%v).read_text(encoding='utf8')
        text=text.split('def trial(n,v):')[1].split('    tick();record(dest,outs)')[0].split("    result['unlinked']")[0]
        return re.sub(r'load\(\d+,','load(V,',text)
    same={1437:1433,1446:1442,1454:1450}[v]
    assert decoder(v)==decoder(same)
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==48
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
