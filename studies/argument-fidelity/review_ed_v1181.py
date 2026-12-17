"""V1181. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_ARGUMENT_FIDELITY_20261217_evidence')
import numpy as np

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    with (E/(name+'.json')).open('x',encoding='utf8')as f:json.dump(val,f,allow_nan=False,indent=1)
checks={};seen={}
for i in range(1179,1181):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))

from dataset_ed_v1178 import verify
ds=verify()
assert ds['source']=='6ae0def5bcc322f4e3d392838908b8e678642232cd06c3795c39b96bc1f68952'
old=read(E/'audit_final.json')
assert all(sha(E/k)==v for k,v in old['pins'].items())
assert sha('scripts/review_ed_v1177.py')==old['source']
for i,j in old['checks'].items():
    assert all(sha(art(i)/k)==v for k,v in j['sha'].items())
assert all('target'not in p and 'source.json' not in p for p in ob(1180,'proposal')['files'])
assert all('targets.json'not in p for p in ob(1179,'proposal')['files'])
assert not any('audit.npz' in p or 'numerical.npz'in p for p in ob(1180,'proposal')['files'])
def detail(n,off,sites,kind,pred,ofs):
    for i,(_,u,v,t)in enumerate(pred):
        a,b=off[i:i+2];order=n['order'][i]
        assert sorted(order)==list(range(b-a))
        assert sites[a:a+3]==[u,v,t]and kind[a:a+3]==[0,1,2]
        assert all(ofs[_]<=j<ofs[_+1]for j in sites[a:b])
        y=[n['values'][a+j]for j in order]
        assert n['out'][i]==(' '.join(y)if all(y)else None)


def handles(n,enc,dec,ofs):
    for route,arm,code in [('before','before','bind'),('onlynoun','before','noun'),('bind','after','bind'),('noun','after','noun'),('front','after','front'),('exchange','after','exchange')]:
        guard()
        a=ar(enc,arm+'_audit');q=ar(enc,arm+'_packet')
        assert np.array_equal(a['o'],ofs)
        assert set(q)=={'kind','modes','offset','neg','P','backup'}
        output=ob(dec,arm+'_'+code)
        loc=a['site'];pred=a['h']
        off=q['offset'].tolist();sites=loc.tolist();H=pred.tolist();k=q['kind'].tolist()
        detail(output,off,sites,k,H,ofs)
        if route=='front':clean=output
        if route=='exchange':
            assert output['order']==clean['order']
            words=clean['values'].copy()
            for l in off[:-1]:words[l],words[l+2]=words[l+2],words[l]
            assert output['values']==words
        ix={h[2]:j for j,h in enumerate(H)}
        assert len(ix)==len(H)
        yield route,H,ix,sites,k,off,output
def calc(name,gen,enc,dec):
    real=False
    if gen==1178:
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
                    swapped=ok2,absent=j is None,emitted=bool(word)))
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

scores,examples=calc('cross',1178,1179,1180)
t=ob(1178,'targets');w=ob(1178,'source')
n=ar(1179,'numerical');o=n['o'];q=ar(1179,'after_packet');a=ar(1179,'after_audit')
check=Counter()
def state(i):
    l,r=o[i:i+2];ix=np.where(a['h'][:,0]==i)[0]
    ptr=q['offset']
    m=[tuple(z[l:r].tobytes()for k,z in n.items()if k!='o')]
    for j in ix:
        s,e=ptr[j:j+2]
        m.append(tuple(q[k][s:e].tobytes()for k in ('kind','P','neg','backup'))+(q['modes'][j].tobytes(),))
    return m
for j,r in enumerate(t):
    if r['variant']=='repeat0':
        assert w[j]==w[j+2]==w[r['base']] and w[j-1]!=w[j+1]
        check['n']+=1;check['identical']+=state(j)==state(j+2)==state(r['base'])
out={}
for arm,events in examples.items():
    table=defaultdict(Counter);seen=Counter()
    for item in events:
        i=item['id'];v=t[i]['variant'];idx=seen[i];seen[i]+=1
        if v.startswith('chain'):
            pos=(t[i]['base']*32+idx*17)%224;other=events[pos]
            assert item['gold']==other['gold']
            table[v].update(dict(standalone=other['correct'],inside=item['correct'],total=1,
                gain=item['correct']and not other['correct'],loss=other['correct']and not item['correct']))
    out[arm]=dict(table)
link=dict(after=ob(1179,'scope'),matched=out,boundary=check,data=ob(1178,'scope'))
print(link['after'],check)
for arm in scores:print(arm,scores[arm]['scores']['total'])
for k,v in scores['front']['scores'].items():
    if k[-1].isalpha() or k.startswith('chain'):print(k,v['total'],v['correct'],v['all_events'],v['loss'])
print(out['front'],scores['front']['pairs'])
guard()
write('cross',scores);write('matched',link);write('local_cross_examples',examples)
write('cross_audit',dict(source=sha(__file__),verify=sha('scripts/dataset_ed_v1178.py'),pins={k.name:sha(k)for k in E.glob('*.json')},inputs=ds,identity1178=False,checks=checks))
