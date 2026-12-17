"""V1214. Reconstruct observed EWT and authored evaluation. Validate each role and modifier position independently. No inference."""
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
E=Path('../outputs/FDT_EVENT_EVIDENCE_20261217_evidence')
import numpy as np
E.mkdir(exist_ok=True)

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1)
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
checks={};seen={}
for i in list(range(1199,1208))+list(range(1209,1214)):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i==1209)
    p=ob(i,'proposal')
    if i!=1209:assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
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
for i in (1200,1202,1203,1204,1206,1207,1212,1213):
    files=ob(i,'proposal')['files']
    assert not any('targets.json'in p or 'conllu'in p for p in files)
    if i in (1203,1207,1213):assert not any('source.json'in p or '_words.json'in p or 'audit.npz'in p or 'scores.npz'in p for p in files)
for i in (1201,1205):
    files=ob(i,'proposal')['files']
    assert not any('dev_'in p or 'transfer_'in p for p in files)
    for u in ('natural','mixed'):
        curve=ob(i,'fit')[u]
        assert len(curve)==13 and np.all(np.diff(curve)<=1.e-7)
def rows_set(rows):return {tuple(u.lower()for u in s)for s in rows}
train=rows_set(ob(1199,'fit_source'));test=rows_set(ob(1199,'source'))
assert not train&test
for i,n in [(1093,'dev_words'),(1121,'words'),(1093,'train_words'),(1157,'source'),(1170,'source'),(1178,'source'),(1186,'source'),(1195,'source')]:
    past=rows_set(ob(i,n))
    assert not train&past and not test&past
stats=ob(1199,'stats');stats.update(frozen=checks[1206]['report']['frozen'])
paths=ob(1206,'counts')['table']
def handles(n,enc,dec,ofs):
    for arm in (['base','filtered'] if n=='temporal'else ['base','syntax','natural','mixed','trusted','filtered']):
        policy='trusted'if arm=='filtered'else arm
        if n=='temporal':enc,dec,stem=1212,1213,'temporal_trusted'
        elif arm=='base' and n!='challenge':
            enc,dec,stem=(1196,1197,'gated')if n=='names'else(1192,1193,n+'_gated')
        else:
            stem=paths[n]['paths'][policy];enc=1206;dec=1207
            if not (art(1207)/(stem+'_canonical.json')).is_file():
                assert sha(art(1206)/(stem+'_packet.npz'))==sha(art(1202)/(stem+'_packet.npz'))
                dec=1203
        a=ar(enc,stem+'_audit');z=ar(enc,stem+'_packet')
        if enc==1206:
            q=ar(enc,('prior'if arm=='base'else n)+'_scores')
            mask=q['old']>=np.log(3)
            if arm=='natural':mask|=q['natural']>=0
            if arm=='mixed':mask|=q['mixed']>=0
            if policy=='trusted':mask|=(q['mixed']>=0)&q['consensus']
            assert set(np.flatnonzero(mask&q['ok']))==set(a['h'][:,2])
            if n in ('cross','fresh','dev','transfer')and arm=='syntax':
                assert all(np.array_equal(z[k],v)for k,v in ar(1192,n+'_gated_packet').items())
        if n=='temporal':stem='temporal'
        if arm=='filtered':
            f=ar(1213,n+'_filter')
            drop=f['drop']
            assert np.array_equal(drop,f['weak']&f['adjunct'])
            assert len(drop)==len(a['h'])
            if drop.any():
                keep=np.repeat(~drop,np.diff(z['offset']))
                a['site']=a['site'][keep];a['h']=a['h'][~drop]
                old=z;z=ar(1213,n+'_packet')
                for k in ('P','kind','clitic','neg','backup'):assert np.array_equal(old[k][keep],z[k])
                assert np.array_equal(np.diff(old['offset'])[~drop],np.diff(z['offset']))
                assert np.array_equal(old['modes'][~drop],z['modes'])
                stem=n+'_checked';dec=1213
        assert np.array_equal(a['o'],ofs)
        assert set(z)=={'P','kind','offset','neg','modes','backup','clitic'}
        off=z['offset'].tolist();sites=a['site'].tolist();H=a['h'].tolist();k=z['kind'].tolist()
        ix={h[2]:j for j,h in enumerate(H)}
        assert len(ix)==len(H)
        for key in ('canonical','counter'):
            guard();output=ob(dec,stem+'_'+key)
            detail(output,off,sites,k,H,ofs)
            if key=='canonical':clean=output
            else:
                assert output['order']==clean['order']
                words=clean['values'].copy()
                for l in off[:-1]:words[l],words[l+2]=words[l+2],words[l]
                assert output['values']==words
            yield arm+'_'+key,H,ix,sites,k,off,output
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
for name,gen in [('dev',None),('transfer',None),('cross',1178),('fresh',1170),('new',1186),('names',1195),('challenge',1199),('temporal',1211)]:
    scores,ex=calc(name,gen,1206,1207)
    out[name]=scores;local[name]={k:v for k,v in ex.items()if k in ('base_canonical','trusted_canonical','filtered_canonical')}
    print(name)
    for arm,row in scores.items():
        s=row['scores']['total']
        assert s['correct']+sum(s[k]for k in ('absent','wrong_role','attachment','sequence','lexical'))==s['total']
        if arm in ('base_canonical','filtered_canonical'):
            print(arm,[s[k]for k in ('correct','total','absent','extra','gain','loss')],row['scores'].get('controls'))
        if arm!='base_canonical':assert s['correct']==scores['base_canonical']['scores']['total']['correct']+s['gain']-s['loss']
guard()

# Independent diagnosis using the previous network, before linear correction.
u=ar(1196,'gated_audit');targets=ob(1195,'targets');rel=ob(1144,'classes')['rel']
off=u['o'][:-1];a,v,b=off+np.array([r['events'][0]['head']for r in targets]).T
def link(j,label):return (u['parent'][j]==v-off)&(u['rel'][j]==rel.index(label))
q=u['logit'][v];miss=q<np.log(3);neg=v-a==2
delta=q[neg]-q[~neg]
diag=dict(missing=int(miss.sum()),both_arcs=int((miss&link(a,'nsubj')&link(b,'obj')).sum()),paired_drop=int((delta<0).sum()),median=float(np.median(delta)))
w=ob(1093,'train_words');t=ar(1144,'train')['target'];o=ar(1113,'train')['o'];W=np.array([s.lower()for row in w for s in row])
idx=np.arange(len(t));off=np.repeat(o[:-1],np.diff(o));gov=t[:,2]+off
def has(mask):return np.bincount(gov[mask&(t[:,2]>=0)],minlength=len(t))>0
inv=has((t[:,3]==rel.index('aux'))&(idx<off+t[gov,0]))
negative=has(np.isin(W,['not',"n't",'n\u2019t']))
diag.update(train_neg_inv=int(((t[:,0]>=0)&inv&negative).sum()),train_total=int((t[:,0]>=0).sum()))
assert (diag['missing'],diag['both_arcs'],diag['paired_drop'],diag['train_neg_inv'])==(131,94,576,11)
for k in ('fit','contrast'):
    f=ar(1200,k)['F'];fix=ar(1204,k)
    assert f[:,15].sum()==0 and fix['fix'][:,3].sum()>0
    assert np.array_equal(fix['cols'],[12,13,14,15,16,27])
    diag[k+'_agreement']=int(fix['fix'][:,3].sum())
f=ar(1210,'frequencies');roots=ob(1096,'roots');diag['frequency']={s:[int(f['trans'][roots.index(s)]),int(f['total'][roots.index(s)])] for s in ['wait','prefer','rest','return','leave']}
assert np.array_equal(np.flatnonzero((f['total']>=10)&(8*(f['trans']+1)<f['total']+2)),f['index'])
diag['valency']=ob(1213,'report')
M=ar(1096,'model');i=roots.index('greet');ids=M['soft'][i].argsort()[-3:][::-1]
diag['shared']=dict(shape=list(M['D'].shape),address=list(map(int,ids)),strength=[float(M['soft'][i,j])for j in ids],lexical=ar(1165,'codes')['address'][i,:6].tolist())
prev=ob(1186,'source');pid=prev.index(['When','can','Gregory','greet','Adam','?']);H=ar(1206,'new_mixed_audit')
ji=int(np.flatnonzero(H['h'][:,0]==pid)[0])
diag['actual']=dict(row=pid,roles=(H['h'][ji,1:]-H['o'][pid]).tolist(),out=ob(1203,'new_mixed_canonical')['out'][ji],counter=ob(1203,'new_mixed_counter')['out'][ji])
raw=ob(1199,'source');gt=ob(1199,'targets')
# Keep matched history and repeated clauses distinct from new examples.
assert sum(len(x['events'])for x in gt)==1986
h=ar(1206,'challenge_mixed_audit');h=h['h'][~ar(1213,'challenge_filter')['drop']]
packet=ar(1213,'challenge_packet');y=ob(1213,'challenge_checked_canonical');ix={int(i):j for j,(i,*_)in enumerate(h)}
def same(i,j):
    p,q=ix[i],ix[j];L=packet['offset']
    return raw[i]==raw[j] and y['out'][p]==y['out'][q]and np.array_equal(packet['modes'][p],packet['modes'][q]) and all(np.array_equal(packet[k][L[p]:L[p+1]],packet[k][L[q]:L[q+1]])for k in ['P','kind','clitic','backup','neg'])
diag['equal_history']=sum(int(same(i,i+2))for i,u in enumerate(gt)if u['variant']=='repeat0')
diag['after']=stats
print(diag)
for k in ('dev','transfer','challenge','names','temporal'):
    print(k,out[k]['filtered_canonical']['scores']['total'])
print(out['challenge']['filtered_canonical']['scores']['adverb'])
guard()
write('scores',out);write('summary',diag);write('local',local);write('checks',checks)
sources={p.name:sha(p)for p in Path('scripts').glob('*ed_v*.py')if re.search(r'_ed_v(1199|120[0-7]|1209|121[0-4])\.py$',p.name)}
pins={p.name:sha(p)for p in E.glob('*.json')}
write('verified',dict(sources=sources,pins=pins,seconds=time.monotonic()-start))
print(sha(E/'verified.json'))
