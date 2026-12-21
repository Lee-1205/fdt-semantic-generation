"""V1519. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_CLAUSE_FIDELITY_20261221_evidence')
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
for i in range(1505,1519):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and (i==1505 or f['exit']['proxy_exit_code']==0)
    p=ob(i,'proposal')
    if i==1505:
        assert f['status']=='STOPPED' and 'TypeError' in (art(i)/'cpu_preflight_owned/stderr.log').read_text()
        assert f['exit']['all_owned_processes_gone'] and f['exit']['proxy_exit_code']!=0
        checks[i]=dict(stopped=True,gone=True,plan=sha(art(i)/'proposal.json'),log=sha(art(i)/'cpu_preflight_owned/stderr.log'))
        continue
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i in (1508,1512,1514,1515,1518):
        assert not any(k.endswith(('source.json','words.json','_audit.npz','_inspect.npz','_routing.npz','conllu'))for k in p['files'])
    if i!=1509:assert not any(k.endswith('.conllu') for k in p['files'])
    if i==1506:
        # A superfluous dev_words hash was inherited. Verify the actual JSON/npz reads independently.
        import ast
        code=ast.parse(Path('scripts/check_ed_v1506.py').read_bytes())
        paths={(ast.literal_eval(q.args[0]),ast.literal_eval(q.args[1]))for q in ast.walk(code) if isinstance(q,ast.Call) and isinstance(q.func,ast.Name) and q.func.id in ('load','read')}
        assert paths=={(1113,'train'),(1094,'grammar'),(1113,'bank'),(1093,'train_words'),(1093,'train_docs'),(1140,'keys'),(1140,'pool'),(1096,'roots')}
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



@lru_cache
def truth(n):
    guard()
    if n in ('probe','source'):
        data=Path('research/artifacts/ed_lines_r217_dec21/en_lines-ud-dev.conllu')
        if n=='source':data=Path('research/artifacts/ed_partut_r217_dec21/en_partut-ud-train.conllu')
        if n=='source':assert sha(data)=='4f0c96e48469f48d7ac984eb8ac44492aa7060ac0d28cf6c721e81afc8e8d7e5'
        else:assert sha(data)=='3aabd1f843517fb615c8760c316a76125af2fff01c59b9a4049fe7c393891d2b'
        version=1509 if n=='source'else 1458;ids=ob(version,'ids');pick=set(ids);parts={}
        for block in data.read_text(encoding='utf8').split('\n\n'):
            if not block.strip():continue
            ident=re.search('^# sent_id = (.+)$',block,re.M)[1]
            if ident not in pick:continue
            assert ident not in parts
            parts[ident]=[r.split('\t')for r in block.splitlines()if r.split('\t')[0].isdigit()]
        rows=[parts[i]for i in ids];docs=[i.rsplit('-',1)[0] for i in ids]
        assert [[r[1] for r in b] for b in rows]==ob(version,'source')
        o=np.r_[0,np.cumsum(list(map(len,rows)))]
        W=[t[1].lower()for b in rows for t in b]
    else:
        refs,docs,o,rows,W=panel(n)
        assert not set(docs)&set(ob(1093,'train_docs'))
    ccomp=0;arcs=set();links=set();triples=set();neg=0;doc={}
    for z,b in enumerate(rows):
        if z%250==0:guard()
        start=int(o[z])
        heads=[int(row[6])-1 for row in b]
        assert [int(row[0])for row in b]==list(range(1,len(b)+1))
        def args(q,rel):return [i for i,r in enumerate(b)if heads[i]==q and r[7]==rel]
        for m,r in enumerate(b):
            ccomp+=r[7]=='ccomp'
            v=heads[m]
            if not(m>0 and v>m and r[7]in ('mark','advmod') and b[v][7]=='ccomp' and heads[v]==m-1):continue
            arcs.add(m+start)
            left=args(v,'nsubj');right=args(v,'obj')
            if b[v][3]!='VERB' or len(left)!=1 or len(right)!=1:continue
            triples.add(m+start)
            for s in args(m-1,'nsubj'):
                u=tuple(start+i for i in (s,m-1,m,left[0],v,right[0]))
                links.add(u);doc[u]=docs[z]
                neg+=any(t[1].lower()in ("n't","not","never","no")for t in b[s:right[0]+1])
    assert np.array_equal(o,ar(1510,'source')['o'] if n=='source'else ar(1464,'full')['o'] if n=='probe' else ar(1462,n)['o'])
    return W,o,rows,links,dict(documents=len(set(docs)),sentences=len(rows),words=len(W),ccomp=ccomp,markers=len(arcs),
        triples=len(triples),links=len(links),positive_docs=len(set(doc.values())),negative_cue=neg)
def norm(x):return [normalize(w.lower())for w in x]
def previous(n):
    i,j=(1460,1461)if n=='probe'else(1455,1456)
    a=ar(i,n+'_inspect');d=ob(j,n)['normal']
    assert ar(i,n+'_topology')['active'].all()and len(a['h'])==len(d)
    return {tuple(a['rows'][u])+tuple(a['h'][u,1:]):d[u]for u in np.flatnonzero(a['selected'][:,0])}
def current(n,i=1465,j=1467):
    a=ar(i,n);rows=a['rows'][a['select']]
    assert np.array_equal(rows,ar(j-1,n+'_audit')['rows'])
    return {tuple(r):v['text'] for r,v in zip(rows,ob(j,n)['normal'],strict=True)}
def score(n,pred):
    W,o,rows,links,total=truth(n)
    good=links&set(pred)
    hits=[u for u in good if pred[u]and norm(pred[u].split())==norm(W[u[0]:u[-1]+1])]
    return dict(candidates=len(pred),positive=len(links),true=len(good),false=len(pred)-len(good),
        recall=len(good)/len(links)if links else None,precision=len(good)/len(pred)if pred else None,
        f1=2*len(good)/(len(links)+len(pred))if pred or links else None,verbalized=sum(bool(pred[k])for k in good),
        text=len(hits),outputs=sum(bool(v)for v in pred.values()))
names=['dev','transfer','probe']
def language(w):
    return [{'’m':'am',"'m":'am',"'re":'are',"’re":'are',"'ve":'have','’ve':'have',"n't":'not',"n’t":'not'}.get(x.lower(),x.lower())for x in w]

def evaluate(n):
    W,o,rows,links,total=truth(n)
    if n=='source':
        total.pop('documents');total.pop('positive_docs')
        old=ob(1512,n)['old'];mid=ob(1512,n)['normal'];tr=ar(1510,n+'_links')
        mask=tr['conservative'][tr['select']];first=ar(1511,n+'_audit')['rows']
    else:
        old=ob(1495,n)['normal'];mid=ob(1508,n)['normal']
        mask=ar(1502,n)['select'][ar(1465,n)['select']];first=ar(1494,n+'_audit')['rows']
    late=ob(1515,n);y=late['normal']
    assert not any(late['erase'])
    final=ar(1513,n+'_audit')['rows']
    assert len(first)==len(final)==len(y)==len(set(map(tuple,final)))
    def assess(indices,out,sel):
        pred={tuple(t):z['text']for t,z,keep in zip(indices,out,sel,strict=True)if keep}
        report=score(n,pred);cnt=Counter()
        for t,hyp in pred.items():
            if not hyp:continue
            s=np.searchsorted(o,t[2],side='right')-1
            start,end=o[s],o[s+1];b=rows[s]
            matches=[]
            for j in range(start,t[0]+1):
                j2=j+len(hyp.split())
                if t[-1]<j2<=end and language(W[j:j2])==language(hyp.split()):matches.append((j,j2))
            if t in links:
                cnt['contiguous']+=bool(matches)
                cnt['whole_excl_punct']+=any(all(b[k-start][3]=='PUNCT'or j<=k<j2 for k in range(start,end))for j,j2 in matches)
                cnt['neg_cue_spans']+=bool(matches)and any(w in ('no','never','not')for w in language(hyp.split()))
            else:
                cnt['off_criterion']+=1
                cnt['off_contiguous']+=bool(matches)
        return dict(report,**{k:cnt[k]for k in ['contiguous','whole_excl_punct','off_criterion','off_contiguous','neg_cue_spans']})
    def variants(sel):
        return dict(before=assess(first,old,sel),initial=assess(first,mid,sel),revised=assess(final,y,sel))
    full=variants(np.ones(len(first),'?'))
    assert all(not x['text'] or x['text']==q['text'] for x,q in zip(old,y))
    return dict(total=total,all=full,conservative=variants(mask))
summary={n:evaluate(n)for n in names+['source']}
def interventions():
    y=ob(1515,'contrast');before=ob(1512,'contrast')
    arr=ob(1509,'contrast');a=ob(1509,'labels')
    ix=np.searchsorted(ar(1510,'contrast')['o'],ar(1513,'contrast_audit')['rows'][:,0],side='right')-1
    assert np.array_equal(ix,np.arange(len(arr)))
    idx={tuple(row):i for i,row in enumerate(arr)}
    expected=[' '.join(x[:-1])for x in arr];p=[];s=[]
    for i,line in enumerate(arr):
        h=expected[i];j=line.index('received') if 'received'in line else line.index('did')
        p.append(h.replace('did not receive','received') if a[i][2]else h.replace('received','did not receive'))
        new=line.copy();second=j-1
        new[1],new[second]=line[second],line[1];s.append(' '.join(new[:-1]))
        assert tuple(p[-1].split()+['.'])in idx and tuple(new)in idx
    def count(x,z):return sum(t==u for t,u in zip(x,z,strict=True))
    assert not any(y['erase'])
    return dict(n=len(ix),prior=count([v['text']for v in before['old']],expected),initial=count([v['text']for v in before['normal']],expected),
        revised=count([v['text']for v in y['normal']],expected),swap=count(y['flip'],s),negate=count(y['polarity'],p),
        old_negate=count(before['polarity'],p),erase=y['erase'].count(None),operator=[sum(1 for v in a if v[0]==j)for j in range(6)])
summary['contrast']=interventions()
def long_check():
    y=ob(1518,'panel');docs=ob(1516,'source');labels=ob(1516,'audit');order=ob(1516,'order')
    assert sorted(order)==list(range(len(docs)))and len(docs)==len(set(map(tuple,docs)))==320
    index={tuple(t):i for i,t in enumerate(labels)}
    exact=[' '.join(row[:-1]).lower()for row in docs]
    assert len(set(exact))==len(exact)
    for n in ('panel','perm'):
        assert np.array_equal(ar(1517,n+'_audit')['sent'],np.arange(len(docs)))
    assert ob(1518,'perm')['normal']==[y['normal'][j]for j in order]
    def partner(t,k):v=list(t);v[k]^=1;return index[tuple(v)]
    assert len(index)==len(docs)
    for i,t in enumerate(labels):
        guard()
        assert y['swap'][i]==exact[partner(t,3)]
        assert y['deny'][i]==exact[partner(t,4)]
        assert y['remove_subject'][i]is None
        z=exact[i].split()
        assert y['remove_amount'][i]==' '.join(z[:-3]+z[-2:])
        assert y['remove_date'][i]==' '.join(z[:-1])
        assert y['remove_aside'][i]==exact[index[(t[0],0,0,*t[3:])]]
        for k in [2,5,6]:
            if k==2 and not t[1]:continue
            m=partner(t,k)
            assert sum(left!=right for left,right in zip(exact[m].split(),z,strict=True))==1
    by_span={}
    for span in [0,5,16]:
        use=[j for j,t in enumerate(labels) if t[1]==span]
        by_span[span]=[len(use),sum(y['normal'][j]==exact[j] for j in use),max(len(docs[j])for j in use)]
    # A single operator or property should not change unrelated event fields.
    z=ar(1517,'panel')
    for i,t in enumerate(labels):
        for k,target in [(2,'sub'),(3,'core'),(4,'negative'),(5,'extra'),(6,'trailing')]:
            if k==2 and not t[1]:continue
            j=partner(t,k)
            for key in z:
                if key in ('owner','repeat'):continue
                left,right=(z[key][z['owner']==r] if key=='sub' else z[key][r]for r in [i,j])
                assert (key==target)==(not np.array_equal(left,right)),(i,j,key,target)
    return dict(rows=len(docs),unique=len(index),matched=sum(a==b for a,b in zip(exact,y['normal'])),by_span=by_span,permutation=len(docs),
        swap=len(docs),negation=len(docs),erase_subject=len(docs),remove_amount=len(docs),remove_date=len(docs),remove_nonempty_aside=sum(t[1]>0 for t in labels),isolated_fields=True)
summary['long']=long_check()
s=ar(1506,'fit')
assert np.allclose(s['left']@s['right'].T,s['score'],atol=1.e-6)
R=ob(1506,'report');R.pop('permitted')
assert s['ok'].sum()==R['accepted'] and s['support'][:,1].sum()==6853
summary['split']=R
assert ob(1515,'dev')['qualifier'][2]==ob(1514,'dev')['normal'][2]['text']
assert ob(1515,'probe')['recipient'][6]==ob(1514,'probe')['normal'][6]['text']
summary['regressions']=dict(v1514=2,resolved=2)
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==14
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
