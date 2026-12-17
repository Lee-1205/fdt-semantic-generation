"""V1169. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_RESIDUAL_CHANNELS_20261217_evidence')
import numpy as np

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    with (E/(name+'.json')).open('x',encoding='utf8')as f:json.dump(val,f,allow_nan=False,indent=1)
checks={};seen={}
for i in range(1155,1169):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i==1158)
    p=ob(i,'proposal')
    if i!=1158:assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']==p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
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
cases={};scores={};window={};paireddocs={}
arms=['plain','plain_adjunct','split','split_adjunct']
paths=['legacy','relearned','residual','rotated']
def detail(n,off,sites,kind,pred,ofs):
    for i,(_,u,v,t)in enumerate(pred):
        a,b=off[i:i+2];order=n['order'][i]
        assert sorted(order)==list(range(b-a))
        assert sites[a:a+3]==[u,v,t]and kind[a:a+3]==[0,1,2]
        assert all(ofs[_]<=j<ofs[_+1]for j in sites[a:b])
        y=[n['values'][a+j]for j in order]
        assert n['out'][i]==(' '.join(y)if all(y)else None)
def aggregate(name,data):
    out={};rec={};docs={};ref,doc,ofs=data
    a=ar(1167,name+'_audit')
    for arm in arms:
        q=ar(1167,name+'_'+arm);off=q['offset'].tolist();kind=q['kind'].tolist()
        sites=a[arm+'_site'].tolist();pred=a[arm+'_h'].tolist()
        index={r[2]:i for i,r in enumerate(pred)}
        assert len(index)==len(pred)
        variants={key:ob(1168,name+'_'+arm+'_'+key)for key in paths}
        if arm=='plain':
            for k,z in ob(1156,name).items():
                variants['order_'+k]=dict(z,values=variants['legacy']['values'])
            assert variants['order_normal']==variants['legacy']
        for key,n in variants.items():
            guard()
            route=arm+'_'+key;detail(n,off,sites,kind,pred,ofs)
            marks=Counter(total=len(ref),predicted=len(pred),emit=sum(bool(i)for i in n['out']))
            results=[];sample=[]
            for g,att,scope,y,whole,size in ref:
                s,sub,v,obj=g;i=index.get(v)
                role=i is not None and pred[i]==g
                marks['roles']+=role
                if i is None:
                    results.append(0);continue
                l,h=off[i:i+2];idx=sites[l:h];slot=dict(zip(idx,kind[l:h]))
                val=n['values'][l:h];ordered=[idx[a]for a in n['order'][i]]
                struct=role and slot==att and len(idx)==len(att)
                bound=struct and ordered==scope
                core=role and all(x==y[scope.index(k)] for x,k in zip(val[:3],g[1:]))
                inv=any(k==13 and a<sub for a,k in att.items())
                eq=bool(n['out'][i])and [normalize(z)for z in n['out'][i].split()]==[normalize(z)for z in y]
                good=bound and eq
                marks.update(dict(structure=struct,role_word=core,order=bound,correct=good,strict=bound and n['out'][i]==' '.join(y),whole=whole and good,long=good and size>32,
                    inv_structure=inv and struct,inv_order=inv and bound,inv_correct=inv and good,wrong_emit=bool(n['out'][i])and not good))
                if inv and struct:assert q['modes'][i,0]
                results.append(int(good))
                if key=='residual'and len(sample)<8 and not good and n['out'][i] and struct:sample.append([g,y,n['out'][i]])
            out[route]=dict(marks);rec[route]=sample;docs[route]=results
    scores[name]=out;cases[name]=rec;paireddocs[name]=docs
    window[name]=[doc[g[0]]for g,*_ in ref]
for part in ('dev','transfer'):aggregate(part,panel(part))
def sums(vals):
    t=Counter()
    for a in vals:t.update(a)
    return dict(t)
nets={}
for path in scores['dev']:
    net=sums([scores[part][path]for part in scores]);nets[path]=net
scores['total']=nets
assert nets['plain_order_old']['correct']==438 and nets['plain_legacy']['correct']==526
def group(p):return np.array(paireddocs['dev'][p]+paireddocs['transfer'][p])
ids=np.unique(window['dev']+window['transfer'],return_inverse=True)[1].reshape(-1)
rng=np.random.default_rng(1169);n=ids.max()+1
draw=rng.integers(0,n,(3000,n));den=np.bincount(ids)[draw].sum(1)
contrast={}
for p,b in [('plain_legacy','plain_order_old'),('plain_residual','plain_legacy'),('split_adjunct_residual','plain_residual'),('split_adjunct_residual','plain_order_old')]:
    delta=group(p)-group(b)
    change=np.bincount(ids,weights=delta)[draw].sum(1)*100/den
    contrast[p+'--'+b]=dict(gain=int(sum(delta>0)),loss=int(sum(delta<0)),interval=np.quantile(change,[.025,.975]).tolist())
print(contrast)
for k,z in nets.items():
    print(k,*[z.get(n,0)for n in ('roles','structure','order','role_word','correct','emit','whole','long','inv_order')])
guard()
E.mkdir()
write('checks',checks);write('web',scores);write('local_web',cases);write('paired',contrast)
