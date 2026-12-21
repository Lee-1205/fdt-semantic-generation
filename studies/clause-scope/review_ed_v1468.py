"""V1468. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_CLAUSE_TRANSFER_20261221_evidence')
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
for i in range(1458,1468):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i in (1461,1467):
        assert not any(k.endswith(('source.json','words.json','_audit.npz','_inspect.npz','_routing.npz','conllu'))for k in p['files'])
    if i>=1459:assert not any(k.endswith('.conllu') for k in p['files'])
    if i==1463:assert not any(k.endswith(('dev.npz','held.npz','transfer.npz','source.json','words.json'))for k in p['files'])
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
    if n=='probe':
        data=Path('research/artifacts/ed_lines_r217_dec21/en_lines-ud-dev.conllu')
        assert sha(data)=='3aabd1f843517fb615c8760c316a76125af2fff01c59b9a4049fe7c393891d2b'
        ids=ob(1458,'ids');pick=set(ids);parts={}
        for block in data.read_text(encoding='utf8').split('\n\n'):
            if not block.strip():continue
            ident=re.search('^# sent_id = (.+)$',block,re.M)[1]
            if ident not in pick:continue
            assert ident not in parts
            parts[ident]=[r.split('\t')for r in block.splitlines()if r.split('\t')[0].isdigit()]
        rows=[parts[i]for i in ids];docs=[i.rsplit('-',1)[0] for i in ids]
        assert [[r[1] for r in b] for b in rows]==ob(1458,'source')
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
    assert np.array_equal(o,ar(1464,'full')['o'] if n=='probe' else ar(1462,n)['o'])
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
def analyze(n):
    W,o,rows,links,total=truth(n)
    base=previous(n);pred=current(n)
    a=ar(1465,n);C={k:i for i,k in enumerate(a['rows'][:,2])}
    assert np.array_equal(a['select'],a['score']>=ar(1463,'fit')['cut'])
    errors=Counter();fp=Counter();edits=Counter();full=ob(1467,n)
    for u in links:
        if u[2] not in C:errors['omitted']+=1;continue
        i=C[u[2]];z=tuple(a['rows'][i])
        errors[''.join(t for j,t in enumerate('spklvr') if u[j]!=z[j])or ('ok' if z in pred else 'gate')]+=1
    for u in set(pred)-links:
        z=np.searchsorted(o,u[2],side='right')-1
        b=rows[z]
        role=lambda i:b[u[i]-o[z]][7]
        head=lambda i:int(b[u[i]-o[z]][6])-1+o[z]
        if role(0)=='nsubj:pass' and head(0)==u[1]:k='passive'
        elif role(0)=='expl':k='expletive'
        elif head(2)==u[4] and head(4)==u[1] and role(4)!='ccomp':k='alternate_'+role(4)
        elif head(2)!=u[4]:k='different_marker_head'
        else:k='other_role_or_tag'
        fp[k]+=1
    for i,(u,v)in enumerate(pred.items()):
        y=full['normal'][i];b=full['swapped'][i]
        assert full['empty'][i]['text']is None and y['text']==v
        assert all(y['head'][j]==b['head'][j] for j in (1,2,4,5) if y['head'][j]not in ('am','are','was','were'))
        assert y['head'][0]==b['head'][3] and y['head'][3]==b['head'][0]
        edits['erased']+=1
        if y['text']and b['text']and y['head'][0]!=y['head'][3]:
            edits['distinct']+=1;edits['changed']+=y['text']!=b['text']
    ctr={}
    for mode in (['no_prior','no_context'] if n=='probe'else []):
        d=ar(1465,mode)
        assert np.array_equal(a['rows'][:,2],d['rows'][:,2])
        observed={tuple(r)for r in d['rows'][d['select']]}
        ctr[mode]=dict(predicted=len(observed),true=len(observed&links),retained=len(observed&set(pred)),lost_true=len((links&set(pred))-observed),new_true=len((links&observed)-set(pred)),changed_choices=int(np.any(a['rows']!=d['rows'],axis=1).sum()))
    return dict(panel=total,baseline=score(n,base),first=score(n,pred),wrong=fp,roles=errors,
        retained=len(set(pred)&set(base)&links),edits=edits,controls=ctr)
summary={n:analyze(n)for n in names}
assert sum(summary[n]['baseline']['true']for n in names[:2])==6
assert not set(panel('dev')[1]) & set(panel('transfer')[1])
summary.update(fit=ob(1463,'report'),lin=ob(1458,'summary'))
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==10
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
