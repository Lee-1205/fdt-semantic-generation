"""V1407. Verify frozen input pins, clause binding, directed interventions, and held English event coverage."""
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
E=Path('../outputs/FDT_CLAUSE_MEANING_20261218_evidence')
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
for i in range(1365,1407):
    if i in (1370,1371):continue
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))

def structured(i,n,sid):
    X=ob(sid,'source');ref=ob(1368 if sid==1365 else sid,'reference')
    a=ar(i,n+'_trusted_audit');z=ar(i,n+'_semantic')
    o=a['o']if i==1366 else ar(i,n+'_routing')['o']
    assert np.array_equal(o,np.r_[0,np.cumsum(list(map(len,X)))])
    D=ob(i+1,n)['plain'];out=D['out']
    def sent(j):return np.searchsorted(o,a['h'][j,2],side='right')-1
    pred={(sent(j),*h[1:]):j for j,h in enumerate(a['h'])}
    assert len(pred)==len(out)==len(a['h'])
    sc=defaultdict(Counter);cnt=Counter()
    actual={};names=[];numbers=[];keys=[]
    if i>1366:
        e=ar(i,n+'_edges')['nodes'];link=ob(i+1,n+'_linked')
        actual={tuple(v):j for j,v in enumerate(e)}
        assert len(actual)==len(e)
    for s,(words,row)in enumerate(zip(X,ref,strict=True)):
        if s%256==0:guard()
        label=row['group'][0];C=sc[label];C['rows']+=1
        C['widest']=max(C['widest'],len(words)-1)
        hits=[];ix=[]
        for ev in row['events']:
            C['events']+=1
            j=pred.get((s,*[o[s]+v for v in ev['head']]))
            ix.append(j);ok=False
            if j is not None:
                C['head']+=1
                l,r=z['offset'][j:j+2];site=a['site'][l:r]-o[s]
                ok=sorted(site.tolist())==ev['core'] and np.array_equal(z['neg'][l:r],[words[v]=='not' for v in site]) and out[j]==' '.join(words[v].lower() for v in ev['core'])
            hits.append(ok);C['emitted']+=int(ok)
        keys.append(ix)
        for u,v,k,m in row['edges']:
            assert words[k]==m
            l,r=ix[u],ix[v];C['total']+=1
            C['both']+=int(hits[u]and hits[v])
            b=actual.get((l,r))
            if b is None:continue
            right=link['normal']['operator'][b]==m
            C['identified']+=int(right)
            if not(hits[u] and hits[v] and right):continue
            assert link['normal']['language'][b]==' '.join([out[l],m,out[r]])
            C['joined']+=1
            if i==1395:
                if label!='local':
                    names.append(l);numbers.append(r)
                assert link['swap']['language'][b]==' '.join([out[r],m,out[l]])
                assert not link['zero']['language'][b]
                op=link['normal']['operator'][b-1]
                assert link['rotate']['language'][b]==' '.join([out[l],op,out[r]])
                cnt['reversed']+=1;cnt['operator_changed']+=int(op!=m)
    if i>=1391:
        ch=ob(i+1,n+'_chains')
        groups=defaultdict(list)
        for ids,text in ch['normal']:
            rows={sent(j)for j in ids}
            if len(rows)==1:groups[next(iter(rows))].append((ids,text))
        for s,(w,row) in enumerate(zip(X,ref,strict=True)):
            C=sc[row['group'][0]]
            C['chain']+=int(groups[s]==[(keys[s],' '.join(x.lower()for x in w[:-1]))])
        if i==1395:
            assert len(names)==ch['subjects'] and len(numbers)==ch['numbers']
            assert all(v['rows']==v['chain'] and v['joined']==v['total'] for v in sc.values())
            exp=[s.split()for s in out]
            for j in names:exp[j][0],exp[j][-1]=exp[j][-1],exp[j][0]
            numbers.sort()
            base=[out[j].split()[-2]for j in numbers]
            assert all(v in {'three','four','five','six','seven','eight'}for v in base)
            for j,w in zip(numbers,base[-1:]+base[:-1]):
                cnt['number_changed']+=int(exp[j][-2]!=w);exp[j][-2]=w
            assert [' '.join(words)for words in exp]==ch['changed_events']
            cnt['reassigned']=len(names)
            for ids,text in ch['changed']:
                s=sent(ids[0]);w=[q.lower()for q in X[s][:-1]]
                for j,ev in zip(ids,ref[s]['events'],strict=True):
                    for site,value in zip(ev['core'],exp[j],strict=True):w[site]=value
                assert ' '.join(w)==text
    return dict(groups=sc,changed=cnt,proposals=len(actual),emitted_heads=len(pred))

def contrasts():
    ref=ob(1368,'reference');o=ar(1377,'fresh_routing')['o'];ret={}
    for k in ['o','cut']:
        z=ar(1384,k);idx={u:j for j,u in enumerate(z['sites'])}
        rows={}
        for s,row in enumerate(ref):
            if row['group'][0]!='local':continue
            _,i,j,m,p,q=row['group']
            for r,b in enumerate(row['events']):
                rows[i,j,m,r,p if r==0 else q,q if r==0 else p]=idx[o[s]+b['head'][1]]
        assert len(rows)==512
        ret[k]={}
        for col,key in [(4,'own'),(5,'remote'),(2,'time')]:
            pairs=[]
            for v,u in rows.items():
                if v[col] not in (0,'before'):continue
                t=list(v);t[col]=1 if col!=2 else 'after'
                pairs.append([u,rows[tuple(t)]])
            assert len(pairs)==256
            a,b=np.asarray(pairs).T;assert np.array_equal(z['prior'][a],z['prior'][b])
            ret[k][key]=dict(total=len(a),changed=int((np.linalg.norm(z['c'][a]-z['c'][b],axis=1)>1e-5).sum()),output=int((z['prediction'][a]!=z['prediction'][b]).sum()))
    return ret

stages=[(i,n,1365) for i,n in [(1366,'fresh'),(1372,'fresh'),(1375,'gate'),(1375,'form'),(1375,'fresh'),(1377,'fresh')]]+[(i,'fresh',1381)for i in [1382,1385]]+[(i,'third',1389)for i in [1391,1393]]+[(1395,n,s)for n,s in [('first',1365),('second',1381),('third',1389)]]
sim={str(i)+'_'+n:structured(i,n,s)for i,n,s in stages}
changes=contrasts()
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
    return refs,docs,ofs


@lru_cache
def front_audit(name):
    w=ob(1093,'dev_words')if name=='dev'else ob(1121,'words')
    mat=[];refs,docs,o=panel(name)
    data=Path('research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-'+('dev'if name=='dev'else'train')+'.conllu')
    blocks=[]
    for block in data.read_text(encoding='utf8').split('\n\n'):
        if len(blocks)==len(docs):break
        if not block.strip():continue
        doc=re.search('^# sent_id = (.+)$',block,re.M)[1].rsplit('-',1)[0]
        b=[r.split('\t')for r in block.splitlines()if r.split('\t')[0].isdigit()]
        if doc!=docs[len(blocks)] or [r[1]for r in b]!= (w[len(blocks)]):continue
        blocks.append(b)
    assert len(blocks)==len(docs)
    return blocks

def forms(words,labels=None):
    ans=[]
    for j,u in enumerate(words):
        x=u.replace('\u2019',"'")
        if x in ("'s","'d") and labels and labels[j][7]=='aux':
            x={("'s","have"):"has",("'s","be"):"is",("'d","would"):"would",("'d","have"):"had"}[x,labels[j][2].lower()]
        elif x in ('ca','wo') and j+1<len(words) and words[j+1] in ("n't","nt","not"):x={'ca':'can','wo':'will'}[x]
        elif x in ("'ve","'ll","'re","'m","n't","nt"):x={"'ve":"have","'ll":"will","'re":"are","'m":"am","n't":"not","nt":"not"}[x]
        ans.append(x)
    return ans
def web(name,enc,compose=False):
    revised=enc is not None
    if not revised:enc=1294
    dec=1406 if compose else enc+1
    refs,docs,o=panel(name);front=front_audit(name)
    base=1397 if enc==1403 else enc
    a=ar(enc,name+('_audit' if enc==1403 else '_trusted_audit'))
    z=ar(enc,name+'_semantic')
    post=ar(base,name+'_accept')['post']
    host=np.where(ar(base+1,name+'_host')['score']>=0,1,2)
    old=ob(base+1,name+'_adj');after=ob(dec,name);arms=dict(final=after['plain'])
    if enc==1403:arms.update(neutral=after['neutral'],flip=after['flip'])
    if enc>=1379:
        u=ar(base,name+'_routing')
        assert np.array_equal(u['o'],o)
        a['h'][:,0]=u['rows'][a['h'][:,0]]
    pred={tuple(g):i for i,g in enumerate(a['h'])}
    assert len(pred)==len(a['h'])
    mat=defaultdict(list);log=[];hist=Counter();shift=Counter();err=[];counts=Counter()
    for g,att,scope,words,whole,n,ext,rel,adj in refs:
        s=g[0];labels=[front[s][u-o[s]]for u in scope]
        target=forms(words,labels)
        idx=list(scope)
        for u in scope:
            if u<g[1] and att[u]==15 and words[scope.index(u)]in("n't","nt") and any(k<u and att[k]==13 for k in scope):
                idx.remove(u);idx.insert(idx.index(g[1])+1,u)
        long=[target[scope.index(k)]for k in idx]
        i=pred.get(tuple(g))
        counts['all']+=1;counts['whole']+=int(whole);counts['over32']+=int(n>32)
        counts['aux']+=int(any(x in (13,14)for x in att.values()))
        if i is None:
            counts['miss']+=1;continue
        l,r=z['offset'][i:i+2];site=a['site'][l:r]
        bound=dict(zip(site,z['kind'][l:r]))==att
        e=[int(x)for x in a['adj'][i]if x>=0]if post[i] else []
        adjunct=(not e and not ext)or (e==ext and host[i]==rel and old['adj'][i]['text']==' '.join(adj) and scope[-1]<ext[0])
        score={};decoded={}
        for arm,y in arms.items():
            out=y['out'][i]or ''
            tokens=out.split()
            ordered=bound and site[y['order'][i]].tolist()==(idx if arm=='expanded'else scope)
            spell=ordered and list(map(normalize,tokens))==list(map(normalize,words))
            strict=ordered and tokens==words
            normal=ordered and forms(tokens)==(long if arm=='expanded' else target)
            state=z
            polarity=all(state['neg'][j+l] for j,k in enumerate(site) if k in att and att[k]==15 and front[s][k-o[s]][2].lower()=='not')
            expanded=ordered and tokens==long and polarity
            score[arm]=dict(same=spell and adjunct,exact=strict and adjunct,norm=normal and adjunct and polarity,long=expanded and adjunct,core=spell,polarity=polarity)
            decoded[arm]=out
            if enc!=1403 and arm=='final':
                assert old['plain'][i]==(y['out'][i] if not post[i] else out+' '+old['adj'][i]['text'] if out and old['adj'][i]['text'] else None)
            for k,v in score[arm].items():
                if v:mat[arm+'_'+k].append(tuple(g))
            for k,v in score[arm].items():hist[arm+'_'+k]+=int(v)
        ans=score['final']['same']
        if ans:
            counts['whole_ok']+=int(whole);counts['over32_ok']+=int(n>32);counts['aux_ok']+=int(any(x in (13,14)for x in att.values()))
        else:
            seq=site[arms['final']['order'][i]].tolist()
            fail='bound' if not bound else 'order' if seq!=scope else 'word' if not score['final']['core'] else 'adjunct'
            counts[fail]+=1
            err.append(dict(i=i,failure=fail,g=g,w=words,adj=adj,out=decoded['final']))
        if len(set(decoded.values()))>1 or not score.get('old',score['final'])['polarity']:
            log.append(dict(i=i,w=words,target=long,outputs=decoded,score=score))
    counts['pred']=len(pred);counts['unmatched']=len(pred)-len(refs)+counts['miss']
    return dict(summary=counts,metrics=hist,shift=shift),dict(changes=log,errors=err,passed=mat)

def linked(name,run=1400,compose=False):
    enc=1397 if run>=1400 else run
    packet=1403 if run==1403 else enc
    refs,_,o=panel(name);gram=front_audit(name)
    a=ar(enc,name+'_trusted_audit');u=ar(enc,name+'_routing');z=ar(min(1400,run),name+'_edges')
    X=ar(packet,name+'_semantic');D=ob(1406 if compose else packet+1,name)['plain']
    y=ob(1406 if compose else run+1,name+'_linked')
    h=a['h'].copy();h[:,0]=u['rows'][h[:,0]]
    front=z.get('front',np.zeros(len(z['nodes']),bool))
    gold={};ids={g[2]:tuple(g) for g,*_ in refs};ref={tuple(g):scope for g,_,scope,*_ in refs}
    for g,*_ in refs:
        k=g[0];v=g[2];doc=gram[k];w=doc[v-o[k]]
        p=o[k]+int(w[6])-1
        if w[7]!='advcl' or p not in ids or p<o[k]:continue
        m=[n[1].lower()for n in doc if n[6]==w[0]and n[7]=='mark'and n[3]=='SCONJ']
        if len(m)!=1:continue
        left,right=sorted([v,p])
        gold[ids[left],ids[right],m[0],bool(v<p)]=v
    cnt=Counter();cnt['all']=len(gold);cnt['front']=sum(k[3] for k in gold)
    good=set(web(name,packet,compose)[1]['passed']['final_core']);facts=set(map(tuple,h))
    cnt['available']=sum(l in facts and r in facts for l,r,_,_ in gold)
    cnt['available_both_core']=sum(l in good and r in good for l,r,_,_ in gold)
    assert not any(y['zero']['language'])
    hit=set()
    for i,((l,r),op,f,text) in enumerate(zip(z['nodes'],y['normal']['operator'],front,y['normal']['language'],strict=True)):
        cnt['proposed']+=1
        key=(tuple(h[l]),tuple(h[r]),op,bool(f))
        cnt['emitted']+=bool(text)
        if text:
            left,right=D['out'][l],D['out'][r]
            expect=op+' '+left+' , '+right if f else ' '.join([left,op,right])
            if run==1403 and f:
                intro=ar(1403,name+'_grammar')['intro'];m=[];sides=[]
                for j in [l,r]:
                    ids=X['offset'][j]+np.array(D['order'][j]);v=[D['values'][idx]for idx in ids]
                    m.extend(d for d,b in zip(v,intro[ids])if b)
                    sides.append(' '.join(d for d,b in zip(v,intro[ids])if not b))
                expect=' '.join(m+[op,sides[0],',',sides[1]])
            assert text==expect
            if 'flip' in y:assert y['flip']['language'][i]!=text
        if key not in gold:continue
        assert key not in hit;hit.add(key)
        cnt['hit']+=1;cnt['hit_front']+=int(f)
        cnt['hit_emitted']+=bool(text)
        cnt['both_core']+=int(key[0]in good and key[1]in good)
    return cnt
def evaluate(n):
    stages={};base=None;prior=None;extra={}
    for i,compose in [(1336,False),(1379,False),(1387,False),(1397,False),(1403,False),(1403,True)]:
        s,b=web(n,i,compose);passing=set(b['passed']['final_same'])
        u=s['summary'];t=passing
        if base is None:base=prior=t
        sc=s['metrics'];assert len(t)==sc['final_same']
        assert len(t)+sum(u[k]for k in ['miss','bound','word','order','adjunct'])==u['all']
        ver=1406 if compose else i+1
        outputs=ob(ver,n)['plain']['out']
        nulls=sum(not outputs[v['i']] for v in b['errors'])
        stages[ver]=dict(summary=u,metrics=sc,null_on_match=nulls,gain=len(t-base),lost=len(base-t),added=len(t-prior),removed=len(prior-t))
        prior=t
    a=ar(1403,n+'_audit');z=ar(1403,n+'_semantic')
    c=ar(1405,n+'_components');w=[x.lower()for row in (ob(1093,'dev_words') if n=='dev'else ob(1121,'words'))for x in row]
    D=ob(1406,n);old=ob(1404,n)
    assert D['absent']==old['neutral']
    assert np.array_equal(c['mark']>0,c['vec'][:,1].any(1))
    empty=(~z['P'][:,:192].any(1))&(~z['backup'].any(1))
    pick=np.flatnonzero(c['mark']);assert empty[pick].all()
    for j in pick:
        assert D['plain']['values'][j]==w[a['site'][j]]
    assert all(not v or v==d for v,d in zip(old['plain']['out'],D['plain']['out'],strict=True))
    rel={i+1:linked(n,i)for i in [1397,1400,1403]}
    rel[1406]=linked(n,1403,True)
    cnt=Counter()
    for j in range(len(z['offset'])-1):
        l,r=z['offset'][j:j+2]
        if not old['plain']['out'][j]:
            cnt['empty_before']+=1;cnt['fixed']+=int(bool(D['plain']['out'][j]))
    for arm in ['plain','neutral','intervene']:
        cnt['words_'+arm]=sum(bool(d)for d in D[arm]['values'])
    cnt['changed']=sum(D['plain']['values'][j]!=D['intervene']['values'][j]for j in pick)
    cnt['different']=sum(not np.array_equal(c['vec'][j,1],c['vec'][pick[i-1],1])for i,j in enumerate(pick))
    cnt['decoded']=len(pick);cnt['empty']=int(empty.sum())
    cnt['composite']=int(c['vec'][:,0].any(1).sum())
    for enc in (1404,1406):
        C=stages[enc];A=ob(enc,n)['plain']['out']
        _,detail=web(n,1403,enc==1406)
        C['blank_lexeme']=sum(1 for v in detail['errors'] if not A[v['i']] and empty[slice(*z['offset'][v['i']:v['i']+2])].any())
    return dict(rows=len(panel(n)[1]),versions=stages,links=rel,lexical=cnt)
english={n:evaluate(n)for n in ['dev','transfer']}
f=ob(1370,'cpu_preflight_owned/final_status')
assert f['actual']['identity_verified'] and f['exit']['all_owned_processes_gone'] and f['exit']['proxy_exit_code']==1
err=art(1370)/'cpu_preflight_owned/stderr.log'
assert 'IndexError: index 17912' in err.read_text('utf8')
failure=dict(code=1370,reason='position outside sequence',plan=sha(art(1370)/'proposal.json'),log=sha(err),final=sha(art(1370)/'cpu_preflight_owned/final_status.json'),gone=True)
assert not art(1371).exists() and len(checks)==40
for i in [1396,1398,1401,1404,1406]:
    for p in ob(i,'proposal')['files']:
        assert not any(x in Path(p).name for x in ('_audit','_routing','dev_words','train_words','source.json','reference.json','target.npz','.conllu'))
        assert not (Path(p).parent==art(1121).resolve() and Path(p).name=='words.json')
for i in [1395,1397,1400,1403,1405]:
    assert not any(Path(p).name in ('reference.json','train_tags.json','dev_tags.json')or p.endswith('.conllu')for p in ob(i,'proposal')['files'])
for n in ['dev','transfer']:
    assert set(ar(1403,n+'_semantic'))=={'P','backup','kind','offset','neg','scope','clitic','modes'}
    assert set(ar(1405,n+'_components'))=={'vec','mark'}
    assert english[n]['versions'][1406]['lost']==0
    assert english[n]['lexical']['changed']==english[n]['lexical']['different']
assert ob(1368,'summary')['changed']=={'local':512}
sources={f.name:sha(f)for f in Path('scripts').glob('*_ed_v*.py')if f.stem.split('_v')[-1]in [str(i)for i in range(1365,1408)]}
assert len(sources)==98,len(sources)
results=dict(fit={str(i):ob(i,k)for i,k in [(1369,'fit'),(1374,'gate'),(1390,'list'),(1399,'fit'),(1402,'fit')]},
    controlled=sim,context=changes,english=english)
guard()
write('scores',results);write('verification',checks)
write('verified',dict(failure=failure,sources=sources,pins={f:sha(E/f)for f in ['scores.json','verification.json']},files=len(seen),
    units=sum(q['report']['calls']for q in checks.values()),solves=sum(q['report']['solves']for q in checks.values()),
    observed_free=min(q['report']['min_free']for q in checks.values()),seconds=sum(q['report']['seconds']for q in checks.values()),stats=watch.stats))
print('VERIFIED',sha(E/'verified.json'),sha(E/'scores.json'),len(checks))