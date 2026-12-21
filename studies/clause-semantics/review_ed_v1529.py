"""V1529. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_CLAUSE_SEMANTICS_20261221_evidence')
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
for i in range(1522,1529):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i in (1525,1526,1527,1528):assert not any(k.endswith(('evaluation.json','_audit.npz','labels.json'))for k in p['files'])
    if i==1527:assert not any(k.endswith(('source.json','words.json'))for k in p['files'])
    if i==1522:assert not any(k.endswith(('dev.npz','source.json','transfer.npz'))for k in p['files'])
    assert not any('simlex'in k.lower() or k.endswith('.conllu') for k in p['files'])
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
def lexical():
    src=ob(1524,'source');pairs=ob(1524,'evaluation');T=ar(1525,'states')
    o=T['o'];N=len(src);G=ar(1525,'panel');msg=ar(1526,'panel')
    audit=ar(1526,'panel_audit');D=ob(1527,'panel')
    assert np.array_equal(o,np.r_[0,np.cumsum(list(map(len,src)))])
    sent=np.searchsorted(o,audit['rows'][:,2],side='right')-1
    assert np.array_equal(sent,np.arange(N))
    pos=np.array([len(w)-4 for w in src])+o[:-1]
    assert np.array_equal(pos,audit['rows'][:,4]) and np.array_equal(pos+2,audit['rows'][:,5])
    assert np.allclose(msg['core'][:,4,:192],T['res'][pos],atol=1e-5)
    assert np.allclose(msg['core'][:,5,:192],T['res'][pos+2],atol=1e-5)
    lower=[' '.join(t[:-1]).lower()for t in src]
    assert len(set(lower))==N
    exact=np.array([x['text']==t for t,x in zip(lower,D['normal'],strict=True)])
    result=dict(unique=N,whole=int(exact.sum()),verb_erased=sum(s is None for s in D['erase']))
    details=[]
    vals={}
    for family in range(2):
        loc=pos+2*family
        P=T['P'][loc];C=T['C'][loc];R=T['res'][loc];Y=G['hidden'][loc]
        J=np.zeros((N,1024),'f')
        np.add.at(J,(np.arange(N)[:,None],T['p'][loc]),T['pw'][loc].astype('f'))
        joined=msg['core'][:,:,:192].reshape(N,-1)
        frame=np.column_stack([joined,msg['negative'].reshape(N,-1)])
        group=np.array([q['indices']for q in pairs if q['family']==family])
        assert group.shape==(72,5)
        a,b,c,swap,deny=group.T
        ok=(np.linalg.norm(P,axis=1)>0)[group[:,:3]].all(1)
        same=(T['g'][loc[a]]==T['g'][loc[b]])&(T['g'][loc[a]]==T['g'][loc[c]])
        assert all(src[u][:loc[u]-o[u]]+src[u][loc[u]-o[u]+1:]==src[v][:loc[v]-o[v]]+src[v][loc[v]-o[v]+1:]for u,v in zip(np.r_[a,a],np.r_[b,c]))
        report=dict(triples=len(a),covered=int(ok.sum()),matched_pos=int((ok&same).sum()),
            mapped=sum(D['exchange'][i]==lower[j] for i,j in zip(a,swap)),negated=sum(D['report_polarity'][i]==lower[j]for i,j in zip(a,deny)),
            exact_all_5=exact[group].all(1).sum(),same_context=np.all(np.isclose(C[a],C[b],atol=1.e-6),axis=1).sum())
        for title,V in dict(membership=J,prior=P,context=C,residual=R,hidden=Y,event=frame).items():
            V=V.astype(float)
            V/=np.maximum(1.e-8,np.linalg.norm(V,axis=1,keepdims=True))
            def cos(g):return (V[g]*V[a]).sum(1)
            delta=cos(b)-cos(c)
            def duel(x,m=ok):
                v=x[m]
                return dict(n=len(v),win=(v>1.e-6).sum(),loss=(v< -1.e-6).sum(),tie=(np.abs(v)<=1.e-6).sum(),avg_delta=v.mean() if len(v)else None)
            per=np.array([d[g].mean()if g.any()else np.nan for d,g in zip(delta.reshape(24,3),ok.reshape(24,3))])
            record=dict(all=duel(delta),same_tag=duel(delta,ok&same),items=duel(per,np.isfinite(per)),
                versus_swap=duel(cos(b)-cos(swap)),versus_negation=duel(cos(b)-cos(deny)))
            report[title]=record
            for j in range(0,len(a),3):
                details.append([family,title,j//3,[src[v][loc[v]-o[v]] for v in group[j,:3]],float(per[j//3])if np.isfinite(per[j//3])else None])
        vals['verb' if family==0 else 'noun']=report
    return dict(result,**vals),details
def gate():
    summary={}
    for n in names+['source']:
        W,o,rows,links,total=truth(n)
        g=ar(1523,n);f=ar(1526,n+'_audit');output=ob(1527,n)['normal']
        assert np.array_equal(g['rows'][g['select']],f['rows'])
        out={tuple(r):p['text']for r,p in zip(f['rows'],output,strict=True)}
        prior={tuple(r):p['text']for r,p in zip(ar(1513,n+'_audit')['rows'],ob(1515,n)['normal'],strict=True)}
        assert all(out[k]==prior[k]for k in out.keys()&prior.keys())
        lost=links&set(prior)-set(out);gained=links&set(out)-set(prior)
        summary[n]=dict(old=score(n,prior),new=score(n,out),lost=len(lost),gained=len(gained),
            speech_loss=sum(bool(prior[k])for k in lost),speech_gain=sum(bool(out[k])for k in gained))
    return summary
summary,items=lexical();summary['gate']=gate()
def simlex():
    from csv import DictReader
    path=Path('research/artifacts/ed_simlex_dec21/SimLex-999.txt')
    assert sha(path)=='065b7f0406494d7daece5b51b38d67f34801fb3e130c319e533fea7661875b73'
    rows=list(DictReader(path.read_text(encoding='utf8').splitlines(),delimiter='\t'))
    assert len(rows)==999
    v=ar(1528,'vectors');keys=ob(1096,'roots')
    index={w:i for i,w in enumerate(keys)}
    ix=np.asarray([[index.get(r[k].lower(),-1)for k in ('word1','word2')]for r in rows])
    keep=ix.min(1)>=0
    a,b=ix[keep].T
    pos=np.array([r['POS']for r in rows]);high=np.array([int(r['SimAssoc333'])for r in rows])[keep]>0
    Y=np.array([float(r['SimLex999'])for r in rows])[keep];assoc=np.array([float(r['Assoc(USF)'])for r in rows])[keep]
    def rank(x):
        _,inv,cnt=np.unique(x,return_counts=True,return_inverse=True)
        return (cnt.cumsum()-.5*(cnt-1))[inv.reshape(-1)]
    def rho(x,y):return float(np.corrcoef(rank(x),rank(y))[0,1])
    rng=np.random.default_rng(1529)
    summary={}
    for title,V in v.items():
        if title=='weight':continue
        guard()
        if title=='membership':
            sites,remap=np.unique(np.r_[a,b],return_inverse=True)
            Z=np.zeros((len(sites),1024),'f')
            Z[np.arange(len(sites))[:,None],V[sites]]=v['weight'][sites]
            Z=Z[remap].reshape(2,len(a),-1)
        else:Z=V[np.stack([a,b])]
        Z=Z.astype('d');Z/=np.maximum(np.linalg.norm(Z,axis=-1,keepdims=True),1.e-10)
        sim=(Z[0]*Z[1]).sum(1)
        summary[title]={}
        for c in ['all','V','N','A','strong_association']:
            m=high if c=='strong_association'else pos[keep]==c if c!='all'else np.ones(len(a),'?')
            results=dict(n=m.sum(),rho=rho(sim[m],Y[m]),association=rho(sim[m],assoc[m])if np.ptp(assoc[m])else None)
            if c in ('V','N','A'):
                # Descriptive permutation band. Word reuse invalidates independent-pair error bars.
                ref=[rho(sim[m],rng.permutation(Y[m]))for _ in range(249)]
                results['shuffle95']=np.quantile(ref,[.025,.975])
            summary[title][c]=results
    return dict(total=dict(Counter(pos.tolist())),covered=dict(Counter(pos[keep].tolist())),unique=len(set(np.r_[a,b])),n=int(keep.sum()),scores=summary)
summary['simlex']=simlex()
def anchor():
    pins=ob(1362,'proposal')['files']
    for name,h in pins.items():
        if 'artifacts'in name:assert sha(name)==h
    q=ar(1096,'model');r=ob(1096,'roots');g=ob(900,'keys');d=ar(900,'split')
    index={w:i for i,w in enumerate(g['vocab'])}
    idx=np.array([index.get(w,1)for w in r]);label=d['parent'][d['ix'][idx,0]]
    E=ar(1362,'edges');saved=ob(1362,'anchors');out={}
    for name in ('prior','residual'):
        h,u,v=E[name+'_edges'];N=np.bincount(h,minlength=1024);live=N>0
        same=np.bincount(h,weights=label[u]==label[v],minlength=1024)
        cur=(same[live]/N[live]).mean()
        assert abs(cur-saved[name]['all']['hit'])<1.e-12
        out[name]=dict(edges=len(u),anchors=live.sum(),hit=cur,prior_shuffle_mean=saved[name]['all']['ref'])
    return out
summary['previous']=anchor()

z=ar(1522,'trace');w=ob(1522,'report');summary['fit']=w
assert np.array_equal(z['fold'],ar(1501,'trace')['fold'])
assert np.array_equal(z['ok'],ar(1463,'trace')['correct'])
assert len(z['ok'])==2331 and z['ok'].sum()==139
for k,f in [('OOF',z['pred']),('raw',ar(1463,'trace')['score'])]:
    cut,tp,fp=w[k];sel=f>=cut
    assert int(z['ok'][sel].sum())==tp and int(sel.sum())==tp+fp
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==7
guard()
E.mkdir(exist_ok=False)
write('items',items);write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification','items']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
