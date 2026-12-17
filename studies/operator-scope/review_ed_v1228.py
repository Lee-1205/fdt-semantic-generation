"""V1228. Reconstruct observed EWT and authored evaluation. Validate each role and modifier position independently. No inference."""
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
E=Path('../outputs/FDT_OPERATOR_SCOPE_20261217_evidence')
import numpy as np


def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1)
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
checks={};seen={}
for i in [i for i in range(1215,1228) if i!=1221]:
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i==1215)
    p=ob(i,'proposal')
    if i!=1215:assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))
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

        refs.append((g,ref,scope,expected,whole,len(b)))
    return refs,docs,ofs
def detail(n,off,sites,kind,pred,ofs):
    for i,(_,u,v,t)in enumerate(pred):
        a,b=off[i:i+2];order=n['order'][i]
        assert sorted(order)==list(range(b-a))
        assert sites[a:a+3]==[u,v,t]and kind[a:a+3]==[0,1,2]
        assert all(ofs[_]<=j<ofs[_+1]for j in sites[a:b])
        y=[n['values'][a+j]for j in order]
        assert n['out'][i]==(' '.join(y)if all(y)else None)


assert not set(ob(1093,'train_docs'))&(set(ob(1093,'dev_docs'))|set(ob(1121,'docs')))

for i in (1217,1218,1219,1220,1222,1223,1224,1225,1226,1227):
    files=ob(i,'proposal')['files']
    assert not any('targets.json'in p or 'conllu'in p for p in files)
    if i in (1218,1220,1224,1227):assert not any('source.json'in p or '_words.json'in p or 'audit.npz'in p or 'scores.npz'in p for p in files)
def handles(n,enc,dec,ofs):
    for arm in ('scope','lexical','last'):
        ap=1219;out={}
        if arm=='scope':
            out={'scope':ob(1220,n+'_relation')}
        elif arm=='lexical':
            if ob(1223,'report')[n]['changed']:ap=1223
            out={k:ob(1224,n+'_'+k)for k in ('number','family')}
            assert out['number']['order']==out['family']['order']
            if ap==1219:assert out['number']==ob(1220,n+'_relation')
        else:
            if ob(1223,'report')[n]['changed']:ap=1223
            if ob(1226,'report')[n]['changed']:ap=1226
            k=1227 if ap==1226 else 1224
            out={'final':ob(k,n+'_family'),'exchange':ob(k,n+'_exchange')}
        a=ar(ap,n+'_trusted_audit');z=ar(ap,n+'_trusted_packet')
        assert set(z)=={'offset','kind','modes','neg','clitic','scope','P','backup'}
        if arm=='last':
            w=out['final']['values'].copy()
            for l in z['offset'][:-1]:w[l],w[l+2]=w[l+2],w[l]
            assert out['exchange']['values']==w and out['exchange']['order']==out['final']['order']
        assert np.array_equal(a['o'],ofs)
        off=z['offset'].tolist();sites=a['site'].tolist();H=a['h'].tolist();k=z['kind'].tolist()
        ix={h[2]:j for j,h in enumerate(H)}
        assert len(ix)==len(H)
        for route,output in out.items():
            guard();detail(output,off,sites,k,H,ofs)
            yield route,H,ix,sites,k,off,output
def calc(name,gen,enc,dec):
    real=not gen
    if real:
        data,docs,ofs=panel(name)
        rows=[(g,att,scope,y,whole,size,g[0],'web')for g,att,scope,y,whole,size in data]
    else:
        raw=ob(gen,'source');t=ob(gen,'targets')
        assert len(raw)==len(t)
        if name=='names':
            for i,s in enumerate(t):s['base']=(i//36)*18+i%18
        ofs=np.r_[0,np.cumsum(list(map(len,raw)))].tolist();rows=[]
        for i,s in enumerate(t):
            for ev in s['events']:
                g=[i]+[x+ofs[i]for x in ev['head']]
                scope=sorted(x+ofs[i]for x in ev['attributes'].values())
                assert [raw[i][x-ofs[i]].lower()for x in scope]==ev['expect']
                rows.append((g,{},scope,ev['expect'],False,len(raw[i]),i,s['variant']))
    prev=None;first=None
    scores={};examples={}
    for route,H,ix,sites,k,off,q in handles(name,enc,dec,ofs):
        events=Counter(h[0]for h in H);index=defaultdict(list)
        stat=defaultdict(Counter);local=[]
        for g,att,scope,y,whole,size,i,variant in rows:
            _,u,v,b=g;j=ix.get(v);gold=' '.join(y)
            role=j is not None and H[j]==g
            seq=[];types={};vals=[];word=None;core=False;typ=[]
            if j is not None:
                l,r=off[j:j+2]
                seq=[sites[l+x]for x in q['order'][j]]
                word=q['out'][j];vals=q['values'][l:r];typ=k[l:r]
                types=dict(zip(sites[l:r],typ))
                core=role and vals[:3]==[y[scope.index(z)]for z in g[1:]]
            struct=role and sorted(seq)==scope and (not real or types==att)
            exact=word==gold;match=exact or (real and bool(word)and list(map(normalize,word.split()))==list(map(normalize,y)))
            good=struct and seq==scope and match
            swap_y=y.copy();x1,x2=scope.index(u),scope.index(b)
            swap_y[x2],swap_y[x1]=y[x1],y[x2]
            ok2=bool(struct and seq==scope and word==' '.join(swap_y))
            rec=dict(id=i,gold=gold,out=word,roles=vals[:3],kind=typ,correct=good,role=role,same_words=match,swapped=ok2,verb=v)
            index[i].append((j,rec))
            for label in {'total',variant,variant.rstrip('0123456789')}:
                z=stat[label]
                z.update(dict(total=1,roles=role,role_word=core,structure=struct,order=struct and seq==scope,
                    text=match,hidden=match and not role,strict=exact and good,correct=good,long=good and size>32,whole=whole and good,
                    swapped=ok2,absent=j is None,emitted=bool(word),wrong_role=not role and j is not None, attachment=role and not struct, sequence=struct and seq!=scope,lexical=struct and seq==scope and not match))
                if first is not None:
                    p=first[len(local)]
                    z.update(dict(gain=good and not p['correct'],loss=p['correct'] and not good,
                        fixed_hidden=p['same_words'] and not p['role']and role and match,
                        lost_text=p['same_words']and not match,added_text=match and not p['same_words']))
            local.append(rec)
        if first is None:first=local
        allrows={};pairs=defaultdict(Counter)
        if not real:
            for i,s in enumerate(t):
                ids=[a for a,_ in index[i]]
                ok=events[i]==len(ids)==len(s['events'])and all(d['correct']for _,d in index[i])and ids==sorted(ids)
                var=s['variant']
                if name=='temporal':stat['verb_'+raw[i][-3]].update(dict(rows=1,emitted_svo=events[i]>0,expected=bool(s['events']),all_correct=ok))
                if not s['events']:
                    stat['controls'].update(dict(rows=1,fp_rows=events[i]>0,extra=events[i]))
                if name=='names':stat[s['group']].update(dict(rows=1,complete=ok))
                allrows[s['group'],s['base'],var]=ok
                for label in {'total',var,var.rstrip('0123456789')}:
                    stat[label].update(dict(rows=1,all_events=ok))
            for (g,b,v),ok in allrows.items():
                if v.endswith('0')and(g,b,v[:-1]+'1')in allrows:
                    pairs[v[:-1]].update(dict(both=ok and allrows[g,b,v[:-1]+'1'],total=1))
        stat['total']['predicted']=len(H)
        stat['total']['extra']=len(set(ix)-set(row[0][2]for row in rows))
        scores[route]=dict(scores=dict(stat),pairs=dict(pairs))
        examples[route]=local
    return scores,examples


out={};local={}
for name,gen in [('dev',None),('transfer',None),('cross',1178),('fresh',1170),('new',1186),('names',1195),('challenge',1199),('temporal',1211),('scope',1216)]:
    scores,ex=calc(name,gen,1206,1207)

    out[name]=scores;local[name]={k:ex[k]for k in ('scope','family','final')}
    print(name,[(a,z['scores']['total']['correct'],z['scores']['total']['extra'],z['scores']['total'].get('gain'),z['scores']['total'].get('loss'))for a,z in scores.items()if a!='exchange'])
    for a,z in scores.items():
        s=z['scores']['total']
        assert s['total']==s['correct']+sum(s[k]for k in ('absent','wrong_role','attachment','sequence','lexical'))
    assert scores['final']['scores']['total']['strict']==scores['exchange']['scores']['total']['swapped']
    base=read(E/'scores.json')[name]['relation']['scores']['total']
    assert all(base[k]==scores['scope']['scores']['total'][k]for k in ('roles','correct','extra','long','whole','absent'))
assert sha(E/'scores.json')=='129d5523b0f958fcf34ed63fdc264a7d56e4738c6b321d7b9a45d5e749480e45'
assert sha(E/'diagnosis.json')=='26a4fe5ee3583bb704d845b075c3f089859ab17c66a2c24e81df2ab97c755a2f'
for i in (1219,1223,1226):
    assert len([k for k in ob(i,'proposal')['files'] if k.endswith('tree_1932.pt')])==1
z=ar(1222,'map')['R']
assert z.shape==(192,96) and np.isfinite(z).all()
for n in ('dev','transfer','challenge','scope'):
    print(n,Counter((p['correct'],q['correct'])for p,q in zip(local[n]['scope'],local[n]['final'])))
write('family',out);write('local_family',local)
write('ablation',dict(maps=ob(1222,'scores'),fixed=ob(1225,'report'),number=ob(1223,'report'),changes=ob(1224,'report'),stems=ob(1226,'report'),revised=ob(1227,'report')))
write('checks_all',checks)
sources={p.name:sha(p)for p in Path('scripts').glob('*_ed_v12*.py')if re.search(r'_ed_v(121[5-9]|122[0-8])\.py$',p.name)}
pins={p.name:sha(p) for p in E.glob('*.json') if p.name!='verified.json'}
assert len(pins)==8
write('verified',dict(pins=pins,sources=sources,versions=list(checks),checked_files=len(seen),time=time.monotonic()-start))
print(sha(E/'verified.json'),len(sources))
