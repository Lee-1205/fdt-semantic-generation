"""V1194. Reconstruct observed EWT and authored evaluation. Validate each role and modifier position independently. No inference."""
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
E=Path('../outputs/FDT_QUESTION_SCOPE_20261217_evidence')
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
for i in (1192,1193):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i==1187)
    p=ob(i,'proposal')
    if i!=1187:assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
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
for i in (1192,1193):
    files=ob(i,'proposal')['files']
    assert not any('targets.json'in p or 'dev_tags.'in p and 'ed_v1188_dec17'not in p or 'conllu'in p for p in files)
    if i==1193:assert not any('source.json'in p or '_words.json'in p or 'audit.npz'in p for p in files)
old=E.parent/'FDT_ARGUMENT_FIDELITY_20261217_evidence'
def handles(n,enc,dec,ofs):
    for arm in ['base','gated']:
        enc,dec=(1188,1189)if arm=='base'else(1192,1193)
        stem=n+'_'+arm
        a=ar(enc,stem+'_audit');z=ar(enc,stem+'_packet')
        assert np.array_equal(a['o'],ofs)
        assert set(z)=={'P','kind','offset','neg','modes','backup','clitic'}
        off=z['offset'].tolist();sites=a['site'].tolist();H=a['h'].tolist();k=z['kind'].tolist()
        ix={h[2]:j for j,h in enumerate(H)}
        assert len(ix)==len(H)
        if arm=='base' and n!='new':
            p,stem0,y0=(1179,'after',ob(1180,'after_front')) if n=='cross'else(1175,n,ob(1176,n+'_front'))
            assert all(np.array_equal(z[h],r)for h,r in ar(p,stem0+'_packet').items())
            assert all(np.array_equal(a['cuts' if h=='segment'else h],r)for h,r in ar(p,stem0+'_audit').items())
            assert ob(dec,stem+'_old')==y0
        for key in (('old','order','exchange') if arm=='base'else ('old','order','exchange','canonical','counter')):
            guard();output=ob(dec,stem+'_'+key)
            detail(output,off,sites,k,H,ofs)
            if key in ('order','canonical'):clean=output
            if key in ('exchange','counter'):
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
                allrows[s['group'],s['base'],var]=ok
                for label in {'total',var,var.rstrip('0123456789')}:
                    stat[label].update(dict(rows=1,all_events=ok))
            for (g,b,v),ok in allrows.items():
                if v.endswith('0')and(g,b,v[:-1]+'1')in allrows:
                    pairs[v[:-1]].update(dict(both=ok and allrows[g,b,v[:-1]+'1'],total=1))
        stat['total']['predicted']=len(H)
        scores[route]=dict(scores=dict(stat),pairs=dict(pairs))
        examples[route]=local
    return scores,examples

out={};local={};pos={};info={}
def breakdown(yes,base):
    return dict(n=len(yes),correct=int(yes.sum()),gain=int((yes&~base).sum()),loss=int((base&~yes).sum()))
for name,gen in [('dev',None),('transfer',None),('cross',1178),('fresh',1170),('new',1186)]:
    scores,ex=calc(name,gen,1192,1193)
    out[name]=scores;local[name]=ex
    print(name,[z['scores']['total']['correct']for z in scores.values()])
    for arm,row in scores.items():
        s=row['scores']['total']
        assert s['correct']+sum(s[k]for k in ('absent','wrong_role','attachment','sequence','lexical'))==s['total']
        assert s['correct']==scores['base_old']['scores']['total']['correct']+s['gain']-s['loss']if arm!='base_old'else True
    if gen is None:
        tags=ob(1094,'grammar')['tags'];q=ar(1192,name+'_tags')
        vocab=ob(1094,'grammar')['seen'];T=[]
        w=ob(1093,'dev_words')if name=='dev'else ob(1121,'words')
        W=[u for y in w for u in y]
        wordsfile=Path('research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-'+('dev' if name=='dev'else 'train')+'.conllu')
        docs=ob(1093,'dev_docs')if name=='dev'else ob(1121,'docs')
        j=0
        for b in wordsfile.read_text(encoding='utf8').split('\n\n'):
            if j==len(w):break
            if not b.strip():continue
            doc=re.search('^# sent_id = (.+)$',b,re.M)[1].rsplit('-',1)[0]
            r=[s.split('\t')for s in b.splitlines()if s.split('\t')[0].isdigit()]
            if doc!=docs[j] or [p[1]for p in r]!=w[j]:continue
            T.extend([tags.index(p[4]) if p[4]in tags else -1 for p in r]);j+=1
        ids=q['loc'];assert ids.tolist()==[i for i,u in enumerate(W)if u.isalpha()and u.lower()not in vocab]
        T=np.asarray(T);assert len(T)==len(W)
        pos[name]={arm:breakdown((T==q[arm])[ids],(T==q['base'])[ids])for arm in ('base','gated')}
        doc_changes=defaultdict(Counter)
        for p,r in zip(ex['base_old'],ex['gated_canonical']):
            doc_changes[docs[p['id']]].update(total=1,gain=r['correct']and not p['correct'],loss=p['correct']and not r['correct'])
        info[name]=dict(documents=len(doc_changes),better=sum(t['gain']>t['loss']for t in doc_changes.values()),worse=sum(t['loss']>t['gain']for t in doc_changes.values()))
assert sum(out[k]['base_old']['scores']['total']['correct']for k in ('dev','transfer'))==582
assert out['fresh']['base_old']['scores']['total']['correct']==1057 and out['cross']['base_old']['scores']['total']['correct']==1138
t=ob(1178,'targets');q=ar(1184,'audit');o=q['offset']
counter={}
for arm in ('base','name','noun','adverb'):
    u=ar(1184,arm);data=[]
    assert len(u['H'])==len(set(int(k) for k,*_ in u['H']))
    by={int(s):[int(j-o[s])for j in (a,v,b)] for s,a,v,b in u['H']}
    for j,i in enumerate(q['rows']):
        if not t[i]['variant'].startswith('wh'):continue
        g=t[i]['events'][0]['head'];data.append((float(u['logit'][o[j]+g[1]]),by.get(j)==g))
    counter[arm]=dict(n=len(data),detected=int(sum(a>=np.log(3)for a,b in data)),roles=sum(b for a,b in data),median=float(np.median([a for a,b in data])))
boundary={}
t=ob(1186,'targets');w=ob(1186,'source')
assert len(t)==len(w)==868 and len(set(map(tuple,w)))==812
for arm in ('base','gated'):
    version=1192 if arm=='gated' else 1188
    a=ar(version,'new_'+arm+'_audit');z=ar(version,'new_'+arm+'_packet')
    def sig(i):
        js=np.where(a['h'][:,0]==i)[0]
        return [tuple(z[k][l:r].tobytes()for k in ('P','backup','kind','neg','clitic'))+(z['modes'][j].tobytes(),)for j in js for l,r in [z['offset'][j:j+2]]]
    seen=Counter()
    for i,r in enumerate(t):
        if r['variant']=='repeat0':
            assert w[i]==w[i+2] and w[i-1]!=w[i+1]
            seen.update(rows=1,identical=sig(i)==sig(i+2),nonempty=bool(sig(i)))
    boundary[arm]=seen
prev=read(E/'scores.json')
first=read(E/'review.json')
for k,h in first['pins'].items():assert sha(E/k)==h
for version,pin in first['checks'].items():
    for k,h in pin['sha'].items():assert sha(art(version)/k)==h
changes={};errors={}
for name,v in out.items():
    guard()
    assert all(v[k]==prev[name][k]for k in ('base_old','base_order','base_exchange'))
    enc=ar(1192,name+'_tags');old=ar(1188,name+'_tags')
    assert np.array_equal(enc['base'],old['base'])and np.array_equal(enc['loc'],old['loc'])
    m=local[name]
    for x,y in [('gated_order','gated_exchange'),('gated_canonical','gated_counter')]:
        assert all(b['swapped'] for a,b in zip(m[x],m[y])if a['correct']and a['gold']==a['out'])
    for key in ('base_old','gated_old','gated_order','gated_canonical'):
        a=v[key]['scores']['total']
        a['extra_predictions']=a['predicted']-a['total']+a['absent']
        assert a['extra_predictions']>=0
    changes[name]={}
    for label,old,new in [('gate','base_old','gated_old'),('order','gated_old','gated_order'),('number','gated_order','gated_canonical')]:
        diff=Counter()
        for l,r in zip(m[old],m[new],strict=True):
            diff.update(gain=r['correct']and not l['correct'],loss=l['correct']and not r['correct'],text_changed=l['out']!=r['out'])
        changes[name][label]=dict(diff)
    errors[name]=dict(Counter(r['id']for r in m['gated_canonical']if not r['correct']))
print(changes,boundary)
guard()
write('gated',out);write('local_gated',local)
write('details',dict(pos=pos,changes=changes,boundary=boundary,documents=info))
write('end',dict(checks=checks,postprocess_calls=0,pins={k.name:sha(k)for k in E.glob('*.json')},source=sha(__file__)))
