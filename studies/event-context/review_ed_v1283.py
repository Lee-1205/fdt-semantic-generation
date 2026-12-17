"""V1283. Resolve both positions before writing either element. Independent event reconstruction, interventions, source audit and three kinds of held observations."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>108*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_EVENT_CONTEXT_20261217_evidence')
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
for i in [j for j in range(1262,1282) if j!=1271]:
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i in (1268,1270))
    p=ob(i,'proposal')
    if i not in (1268,1270):assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))
for i in (1268,1269,1274,1276,1278,1281):
    for file in ob(i,'proposal')['files']:
        assert not any(x in file for x in ('source.json','words.json','audit.npz','reference.json','targets.npz','score.npz','conllu'))
for i in (1263,1264,1265,1267,1273,1275,1280):
    assert not any(x in file for file in ob(i,'proposal')['files']for x in ('reference.json','targets.npz','score.npz','conllu'))
previous=E.parent/'FDT_OUTPUT_TRANSFER_20261217_evidence'
assert sha(previous/'verified.json')=='5def02d0a3cc4e8452e409029fce64fda1a127094185156cd060dd726266ba05'
for k,v in read(previous/'verified.json')['pins'].items():assert sha(previous/k)==v
for k,h in read(previous/'verification.json').items():
    if int(k) in (1255,1256):
        for n,hs in h['sha'].items():assert sha(art(k)/n)==hs
def combine():
    gs=[ar(i,'pred')for i in range(1263,1266)]
    p={k:np.concatenate([q[k]for q in gs])for k in gs[0]}
    assert np.array_equal(p['coverage'],ar(1255,'pred')['coverage'])and np.array_equal(p['raw'],ar(1233,'pred')['true'])
    return p
p=combine()
m=ar(1104,'score');at=m['at'];y=m['reference'];a,b=[ar(1105,'diagnostic')[k]for k in ('a','b')]
Y=np.full(153559,-1);Y[at]=y
f=ar(1100,'dev_audit')['family']
train=ar(1100,'fit_audit')['family'][ar(1101,'targets')['at']]
held=~np.isin(f[a],train)
t=ar(1233,'pred')['swap'];z=at[(Y[at]>=0)&(Y[at]==Y[t[at]])&(t[at]!=at)&(f[at]>=0)]
sub=~np.isin(f[z],train)
def compare_hits(ix,jx=None):
    out=dict(n=len(ix))
    t0=None
    for k,v in p.items():
        hit=v[ix]==Y[ix]
        if jx is not None:hit &= v[jx]==Y[jx]
        if k=='coverage':t0=hit
        out[k]=dict(hit=int(hit.sum()),gain=int((hit&~t0).sum()),loss=int((~hit&t0).sum()))
        if jx is not None:out[k]['split']=int((v[ix]!=v[jx]).sum())
    return out
assert np.all(f[z]==f[t[z]])and np.all(f[a]==f[b])and np.all(Y[a]!=Y[b])
sem={k:compare_hits(at[m[k]])for k in ('supported','withheld_supported','strict_novel_supported','all')}
sem.update(diff=compare_hits(a,b),diff_ex=compare_hits(a[held],b[held]),same=compare_hits(z,t[z]),same_ex=compare_hits(z[sub],t[z[sub]]))
assert sem['diff']['coverage']['hit']==94 and sem['supported']['coverage']['hit']==5361
assert np.all(f[a[held&(p['primary'][a]==Y[a])&(p['primary'][b]==Y[b])]]==9976)
# Verification and contrasts require raw annotation only on this side.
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
def webscore(name):
    refs,docs,ofs=panel(name)
    R=ob(1276,name);A=ar(1275,name+'_trusted_audit');Z=ar(1275,name+'_trusted_packet')
    assert ob(1269,name)==R and R['normal']==ob(1227 if name=='dev'else 1224,name+'_family')
    assert np.array_equal(A['o'],ofs)
    pred={tuple(row):i for i,row in enumerate(A['h'].tolist())}
    assert len(pred)==len(A['h'])
    stats=Counter();cases=[];host=ar(1278,name)
    for g,att,scope,words,whole,n,ext,role,extra in refs:
        stats.update(total=1,with_adj=int(bool(ext)))
        i=pred.get(tuple(g))
        if i is None:continue
        l,r=Z['offset'][i:i+2]
        order=R['normal']['order'][i];sites=A['site'][l:r]
        types=dict(zip(sites,Z['kind'][l:r]))
        def match(x,y):return bool(x) and list(map(normalize,x.split()))==list(map(normalize,y))
        ok=types==att and sites[order].tolist()==scope and match(R['normal']['out'][i],words)
        stats.update(core=ok,core_with=ok and bool(ext),match_head=1)
        for label in ['full','strict']:
            sk=label+'_'
            present=label=='full' or R['adj'][i]['strict']
            e=[int(j)for j in A['adj'][i]if j>=0]if present else []
            good=bool(e) and e==ext
            loc=good and R['adj'][i]['role']==role
            lexical=good and R['adj'][i]['text']==' '.join(extra)
            valid=ok and e==ext and (not ext or loc and lexical)and match(R[label][i],words+extra)and (not ext or scope[-1]<ext[0])
            if label=='strict'and good:
                stats['goldrole'+str(role)]+=1
                for k,q in host.items():
                    if k=='score':continue
                    right=int(q[i])==role
                    stats['host_'+k]+=int(right)
                    stats['out_'+k]+=int(right and lexical and ok and scope[-1]<ext[0]and match(R[label][i],words+extra))
                    stats['host_gain_'+k]+=int(right and not loc)
                    stats['host_loss_'+k]+=int(not right and loc)
            if e and (not loc or not lexical):cases.append([label,i,g,words,extra,role,R['adj'][i]])
            stats.update({sk+k:int(w) for k,w in dict(selected=bool(e),location=good,governor=loc,lexical=lexical,both=loc and lexical,false_insert=bool(e)and not ext,accepted=valid,better=valid and bool(ext),worse=ok and not ext and not valid).items()})
    for label in ('full','strict'):
        stats[label+'_total_emits']=sum(bool(y['values'])and(label=='full'or y['strict'])for y in R['adj'])
    return dict(stats),cases

web={};errors={}
for name in ('dev','transfer'):web[name],errors[name]=webscore(name)
assert not set(ob(1093,'train_docs'))&(set(ob(1093,'dev_docs'))|set(ob(1121,'docs')))
trainer=ar(1277,'fit_only');docs=np.array(ob(1093,'train_docs'))[trainer['sel'][:,0]]
for fold in range(4):assert not set(docs[trainer['fold']==fold])&set(docs[trainer['fold']!=fold])
for k in ('single','joint'):assert int(((trainer[k]>=0)==(trainer['y']>0)).sum())==ob(1277,'report')['results'][k]['oof']
def authored(sid,enc,dec,k):
    guard()
    S=ob(sid,'source');G=ob(sid,'reference')
    R=ob(dec,k);Q=ar(enc,k+'_trusted_scene');Z=ar(enc,k+'_trusted_packet')
    D=ar(dec,k+'_sense');H=ar(enc,k+'_trusted_audit')
    assert len(S)==len(G) and np.array_equal(np.diff(H['o']),list(map(len,S)))
    assert set(Q)=={'P','backup','live','role','strict','X','missing'}and Q['X'].shape==(len(H['h']),594)
    assert set(Z)=={'kind','P','offset','scope','backup','modes','neg','clitic'}
    pred={tuple(t):i for i,t in enumerate(H['h'])}
    assert len(pred)==len(H['h'])
    outcomes=defaultdict(Counter);groups=defaultdict(list);issues=[]
    for i,q in enumerate(G):
        p=q['kind'];o=int(H['o'][i])
        for e in q['events']:
            c=outcomes[p];c['n']+=1
            x=lambda ix:' '.join(S[i][j]for j in ix).lower()
            core=x(e['core']);tail=x(e['tail']);target=core+' '+tail
            j=pred.get((i,*(o+np.array(e['head']))))
            if j is None:
                issues.append([i,target,'missing']);continue
            c['heads']+=1
            groups[p,str(q['group'])].append(j)
            l,r=Z['offset'][j:j+2];idx=H['site'][l:r]
            k0=R['normal']['order'][j];vv=R['normal']['values'][l:r]
            assert sorted(k0)==list(range(r-l))and np.array_equal(idx[:3],o+np.array(e['head']))
            assert R['normal']['out'][j]==(' '.join(vv[u]for u in k0) if all(vv)else None)
            at=H['adj'][j];ss=at[at>=0]-o
            seq=R['adj'][j]['values']
            assert len(ss)==len(seq)
            core_ok=core==R['normal']['out'][j] and e['core']==(idx[k0]-o).tolist()
            tail_ok=tail==R['adj'][j]['text']and e['tail']==ss.tolist()
            ok=core_ok and tail_ok and target==R['strict'][j]and target==R['full'][j]
            c.update(core=int(core_ok),tail=int(tail_ok),full=int(ok))
            if not ok:issues.append([i,target,R['full'][j]])
            if ok:
                a,v,b=e['head'];w=e['core'].copy();ai,bi=w.index(a),w.index(b);w[ai],w[bi]=b,a
                assert w[ai]==b and w[bi]==a and sorted(w)==e['core']
                c['reversal']+=int(x(w)==R['switched']['out'][j])
                donor=R['adj'][j-1]['text']
                if donor and donor!=tail:
                    c['changed']+=1;c['transfer']+=int(R['swap'][j]==core+' '+donor)
    tests=Counter()
    def sig(i):
        l,r=Z['offset'][i:i+2]
        return tuple(a[i].tobytes()if k=='modes'else a[l:r].tobytes()for k,a in Z.items()if k!='offset')
    for (p,x),ids in groups.items():
        if p=='place' and sid==1266 and len(ids)==4:
            tests.update(groups=1,identical=int(len(set(map(sig,ids)))==1),
                stable_prior=int(len(np.unique(D['prior'][ids],axis=0))==1),
                distinct_C=int(len(np.unique(Q['X'][ids,201:],axis=0))==4),
                distinct_text=int(len({R['full'][i]for i in ids})==4))
            for label in ('coverage','primary','control'):tests[label]+=int(len(set(D[label][ids]))>1)
    dup=defaultdict(list)
    for i,q in enumerate(G):
        if q['kind']=='repeat':
            j=pred.get((i,*(H['o'][i]+np.array(q['events'][0]['head']))))
            if j is not None:dup[q['group'][0]].append(j)
    for ids in dup.values():
        if len(ids)!=2:continue
        i,j=ids
        tests.update(repeat=1,repeat_match=int(sig(i)==sig(j) and all(np.array_equal(v[i],v[j])for v in Q.values())and R['full'][i]==R['full'][j]))
    return dict(sets=outcomes,tests=tests,unexpected=len(pred)-sum(c['heads']for c in outcomes.values())),issues
authored_results={}
for sid,enc,dec,k in [(1266,1267,1268,'fresh'),(1266,1273,1274,'fresh'),(1272,1273,1274,'control'),*((1272,1275,1276,k)for k in ('names','verbs','joint')),(1279,1280,1281,'before'),(1279,1280,1281,'after')]:
    key=str(enc)+'_'+k
    authored_results[key],errors[key]=authored(sid,enc,dec,k)
    print(key,sum(x['full']for x in authored_results[key]['sets'].values()),authored_results[key]['tests'])
guard()
sources={p.name:sha(p)for p in Path('scripts').glob('*_ed_v12*.py')if re.search(r'_ed_v12(6[2-9]|7[0-9]|8[0-3])\.py$',p.name)}
assert sha(E/'verified.json')=='64eae96ca830329dc6d0d56132b63dd7b947f2d390fafddb2271968fd3f49c66'
v1=read(E/'scores.json')
for key,x in authored_results.items():
    for j,tbl in x['sets'].items():
        for w,v in tbl.items():
            if w!='reversal':assert v==v1['synthetic'][key]['sets'][j][w]
assert sem==v1['semantic'] and web==v1['web']
assert all(c['reversal']==c['full']for k in ('1273_fresh','1275_joint','1280_after')for c in authored_results[k]['sets'].values())
E=E/'corrected'
E.mkdir()
write('verification',checks)
write('scores',dict(semantic=sem,web=web,synthetic=authored_results,fit=ob(1262,'fit'),host=ob(1277,'report')))
write('errors',errors)
write('verified',dict(sources=sources,pins={p.name:sha(p)for p in E.glob('*.json')},checked=len(seen),terminal=list(checks)))
print(len(sources),len(seen),sha(E/'verified.json'))
