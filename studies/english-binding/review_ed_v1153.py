"""V1153. Post-run independent score and audit. No inference. Run only once in the local research root."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>110*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_ENGLISH_BINDING_20261217_evidence')
import numpy as np

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter
files={};checks={}
for i in [1150,1151,1152]:
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified'] and f['exit']['all_owned_processes_gone'] and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']==p['max_calls']and not f['report']['updates']
    for k,v in p['files'].items():assert sha(k)==v
    checks[i]=f['report']['plan_SHA']
    files[i]={x.name:sha(x)for x in art(i).iterdir()if x.is_file()}
spec=[('det','amod','nummod','compound','nmod:poss'),('aux','advmod','obl:unmarked','compound:prt'),('det','amod','nummod','compound','nmod:poss')]
keys=[None]*3+[(t,r,b)for t,labels in enumerate(spec)for r in labels for b in [-1,1]]
def normalize(x):return 'not'if x in ("n't","n\u2019t")else x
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
    pred=ar(1148,name)['tree_normal'].tolist()
    index={x[2]:i for i,x in enumerate(pred)};assert len(index)==len(pred)
    site=ar(1151,name+'_audit')['site'].tolist()
    payload=ar(1151,name);off=payload['offset'].tolist();kind=payload['kind'].tolist()
    assert len(off)==len(pred)+1
    result=ob(1152,name);perm=result['perm']
    n=result['normal'];ex=result['exchange'];old=result['old']
    assert sorted(perm)==list(range(len(site)))
    assert ex['values']==[n['values'][j]for j in perm]
    marks['candidate']=len(pred)
    for i,x in enumerate(pred):
        l,r=off[i:i+2]
        assert site[l:l+3]==x[1:] and all(ofs[x[0]]<=a<ofs[x[0]+1]for a in site[l:r])
        assert all(perm[j]==j for j in range(l,l+3))
        assert all(kind[j]==kind[perm[j]] and (perm[j]==j or not l<=perm[j]<r)for j in range(l+3,r))
        for z in [n,ex,old]:
            a=z['order'][i];assert sorted(a)==list(range(r-l))
            y=[z['values'][l+j]for j in a]
            assert z['out'][i]==(' '.join(y)if all(y)else None)
        marks['emit']+=bool(n['out'][i]);marks['before_emit']+=bool(old['out'][i])
        marks['exchange_common']+=bool(n['out'][i] and ex['out'][i])
        marks['exchange_text_changed']+=bool(n['out'][i] and ex['out'][i] and n['out'][i]!=ex['out'][i])
        marks['exchange_changed_nonempty']+=sum(bool(a and b and a!=b)for a,b in zip(n['values'][l:r],ex['values'][l:r]))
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
        marks['whole']+=whole
        marks['gold']+=1;marks['modified']+=len(ref)>3
        i=index.get(v);same=i is not None and pred[i]==g
        marks['roles']+=same
        if i is not None:
            l,r=off[i:i+2];ids=site[l:r];vals=n['values'][l:r];actual=n['out'][i]
            d=dict(zip(ids,kind[l:r]));txt=dict(zip(ids,vals))
            idx=[ids[j] for j in n['order'][i]]
            assert len(d)==r-l
        else:
            d={};txt={};idx=[];actual=None
        flags=[]
        for label,sel in [('neg',[u for u in scope if normalize(W[u])in ('no','not','never')]),
          ('qty',[u for u in scope if b[u-o][7]=='nummod']),
          ('time',[u for u in scope if W[u]in ('yesterday','today','now','tomorrow','later','recently','always','soon','currently','already','previously','then')])]:
            if not sel:continue
            found=all(d.get(u)==ref[u]and normalize(txt.get(u))==normalize(W[u])for u in sel)
            marks[label]+=1;marks[label+'_emit']+=bool(actual);marks[label+'_bound']+=bool(same and actual and found)
            if actual and not found:
                flags.append(label);marks[label+'_lost']+=1
                if label=='neg' and not any(normalize(w)in ('no','not','never')for w in vals):marks['neg_absent']+=1
        for route,y in [('new',n),('before',old)]:
            if i is None:continue
            emit=y['out'][i];values=y['values'][l:r]
            ok=same and d==ref
            exact=ok and all(w==W[u] for u,w in zip(ids,values))
            eq=ok and all(normalize(w)==normalize(W[u])for u,w in zip(ids,values))
            for tag,test in [('emit_gold',bool(emit)),('structure',ok),('core',same and values[:3]==[W[u]for u in core]),('lexical',exact),('norm',eq),('strict',exact and idx==scope),('ordered',eq and idx==scope),('modified',len(ref)>3 and eq and idx==scope),('whole',whole and eq and idx==scope),('whole_strict',whole and exact and idx==scope),('long',len(b)>32 and eq and idx==scope)]:
                marks[route+'_'+tag]+=test
        if i is not None and same:
            p=set(zip(d.keys(),d.values()));q=set(zip(ref.keys(),ref.values()))
            marks['missing']+=bool(q-p);marks['surplus']+=bool(p-q);marks['both']+=bool(p-q and q-p)
            if d==ref:marks['order_bad']+=idx!=scope;marks['no_words']+=not actual
        examples.append(dict(event=g,ref=expected,pred=actual,flags=flags,whole=whole,same_roles=same,structure=d==ref,order=idx==scope))
    return marks,examples
summary={};raw={};total=Counter()
for name in ['dev','transfer']:
    score,raw[name]=panel(name);summary[name]=dict(score);total.update(score)
summary['all']=dict(total)
assert total['gold']==1195 and total['roles']==901 and total['before_core']==755
guard()
for fname,a in [('clauses',summary),('local_clauses',raw),('clause_verification',dict(plans=checks,hashes=files,calls=0,clauses=sha(E/'clauses.json')if (E/'clauses.json').exists()else None))]:
    if fname=='clause_verification':a['clauses']=sha(E/'clauses.json')
    with (E/(fname+'.json')).open('x',encoding='utf8')as f:json.dump(a,f,indent=1,allow_nan=False)
print(summary['all'])
