"""V1521. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_CLAUSE_MEMORY_20261221_evidence')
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
for i in (1510,1520):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    assert not any(k.endswith(('.conllu','_audit.npz','labels.json'))for k in p['files'])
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
def memory(n):
    z=ar(1510,n+'_links');o=ar(1510,n+'_inputs')['o']
    if n=='source':gold=truth(n)[3]
    else:
        gold=set()
        for i,row in enumerate(ob(1509,'contrast')):
            j=row.index('whether')if 'whether'in row else row.index('that')
            q=row.index('received')if 'received'in row else row.index('receive')
            v=q-1 if row[q]=='received'else q-3
            r=len(row)-2-int(row[-2]=='yesterday')-int(row[-2]=='"')
            gold.add(tuple(o[i]+c for c in (1,j-1,j,v,q,r)))
        assert len(gold)==96
    metrics={}
    original=set(map(tuple,z['rows'][z['select']]))
    for mode in ('full','no_context','no_prior','grammar','rotated'):
        tr=z if mode=='full'else ar(1520,n+'_'+mode+'_links')
        assert np.array_equal(tr['rows'][:,2],z['rows'][:,2])
        predicted=set(map(tuple,tr['rows'][tr['select']]))
        tp=len(predicted&gold);lost=len((original-predicted)&gold);gain=len((predicted-original)&gold)
        metrics[mode]=dict(selected=len(predicted),tp=tp,precision=tp/len(predicted)if predicted else None,recall=tp/len(gold),
            f1=2*tp/(len(predicted)+len(gold)),lost=lost,gained=gain,flips=len(original^predicted))
    return metrics
summary=dict(source=memory('source'),contrast=memory('contrast'))

def syntax():
    W,o,rows,_,_=truth('source')
    cls=ob(1144,'classes')
    tar=np.asarray([int(w[6])for row in rows for w in row])
    role=np.asarray([w[7] for row in rows for w in row])
    xpos=np.asarray([w[3]for row in rows for w in row])
    assert len(tar)==43340
    mask=(xpos!='PUNCT')
    arg=np.isin(role,['nsubj','obj','iobj'])
    output={}
    for mode in ['full','no_context','no_prior','grammar','rotated']:
        guard()
        d=ar(1510,'source')if mode=='full'else ar(1520,'source_'+mode)
        pred=np.zeros(len(tar),'i')
        F=d['F'].astype('f')
        for j,(a,b) in enumerate(zip(o,o[1:])):
            u,v=d['J'][j:j+2]
            A=d['A'][u:v,0].reshape(b-a,b-a).astype('f')
            pred[a:b]=np.column_stack([F[a:b,1],A]).argmax(1)
        guess=np.asarray(cls['rel'])[F[:,2:53].argmax(1)]
        hit=(tar==pred);las=hit&(role==guess)
        if mode=='full':base=las.copy()
        gain=np.add.reduceat(((las&~base&mask)*1-(~las&base&mask)*1),o[:-1])
        def block(m):
            return dict(tokens=m.sum(),uas=(m&hit).sum(),las=(m&las).sum(),gains=(m&las&~base).sum(),losses=(m&base&~las).sum())
        output[mode]=dict(lexical=block(mask),arguments=block(arg),clauses=block(role=='ccomp'),
            sentence_win=(gain>0).sum(),sentence_loss=(gain<0).sum(),sentence_tie=(gain==0).sum())
    return output
summary['syntax']=syntax()

def why():
    W,o,rows,links,_=truth('source');s=ar(1510,'source_links')
    idx={t[2]:i for i,t in enumerate(s['rows'])}
    h=ar(1513,'source_audit');d=ob(1515,'source')
    present={tuple(t):i for i,t in enumerate(h['rows'])}
    assert len(present)==s['select'].sum() and len(links)==len(set(t[2] for t in links))
    counts=Counter();flags=Counter();spans={}
    for t in links:
        j=idx.get(t[2]);line=np.searchsorted(o,t[2],side='right')-1
        length=len(rows[line])
        k='<=20'if length<=20 else '21-40'if length<=40 else '41+'
        b=spans.setdefault(k,[0,0,0]);b[0]+=1
        if t in present:
            b[1]+=1;i=present[t]
            if d['normal'][i]['text']:counts['expressed']+=1;b[2]+=1
            else:
                gap=h['flags'][i].any()
                miss=any(w is None for p in d['normal'][i]['parts']for w in p)
                counts['gap_and_lex'if gap and miss else 'gap'if gap else 'lex'if miss else 'other']+=1
        elif j is None:counts['ineligible']+=1
        elif not s['select'][j]:counts['below_cut']+=1
        else:
            counts['wrong_bind']+=1
            for field,ok in zip(['outer_subject','outer_predicate','marker','inner_subject','inner_predicate','inner_object'],s['rows'][j]==t):
                if not ok:flags[field]+=1
    return dict(funnel=counts,misbound_fields=flags,by_sentence_tokens=spans)
summary['why']=why()
print(summary['why'])
def ceiling():
    W,o,rows,links,_=truth('source')
    ret={}
    for mode in ('full','no_context','no_prior','grammar','rotated'):
        tr=ar(1510,'source_links') if mode=='full'else ar(1520,'source_'+mode+'_links')
        selected=set(map(tuple,tr['rows'][tr['select']]))
        all_rows=set(map(tuple,tr['rows']))
        more=(all_rows-selected)&links
        ret[mode]=dict(before_cut=len(all_rows),before_correct=len(all_rows&links),would_recover=len(more),extra_false=len(all_rows-selected)-len(more))
    return ret
summary['ceiling']=ceiling()
print(summary['ceiling'])
reports=[q['report']for i,q in checks.items()if 'report'in q and i==1520]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==2
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
