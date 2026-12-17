"""V1316. Independent evaluation of role switch, subordinate scope and measured temporal relations."""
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
E=Path('../outputs/FDT_SEMANTIC_BINDING_20261217_evidence')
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
for i in range(1284,1316):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))
for i in (1290,1293,1295,1298,1302,1305,1307,1310,1313,1315):
    assert not any(x in file for file in ob(i,'proposal')['files']for x in ('source.json','words.json','audit.npz','reference.json','targets.npz','score.npz','conllu','offset_check'))
for i in (1287,1289,1292,1294,1297,1299,1301,1304,1306,1309,1312,1314):
    assert not any(x in file for file in ob(i,'proposal')['files']for x in ('reference.json','targets.npz','score.npz','conllu'))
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


def score(name,mode='context_real_gate',source='orient_real',decoded=None):
    refs,docs,o=panel(name);P=ar(1285,name)
    R=ob(1276,name);Z=ar(1275,name+'_trusted_packet');A=ar(1275,name+'_trusted_audit');Q=ar(1275,name+'_trusted_scene')
    pred={tuple(g):i for i,g in enumerate(A['h'])}
    sel=Q['strict']if mode=='old'else P[mode]
    host=np.where(P[source]>=0,1,2)
    stats=Counter();cases=[];rep=[];success=[]
    for g,att,scope,words,whole,n,ext,h,extra in refs:
        i=pred.get(tuple(g));stats['n']+=1;success.append(False)
        if i is None:continue
        l,r=Z['offset'][i:i+2];site=A['site'][l:r]
        norm=R['normal'];order=norm['order'][i]
        ok=dict(zip(site,Z['kind'][l:r]))==att and site[order].tolist()==scope
        core=norm['out'][i] if decoded is None else decoded[i]
        lex=ok and bool(core)and list(map(normalize,core.split()))==list(map(normalize,words))
        e=[int(z)for z in A['adj'][i]if z>=0]if sel[i] else []
        good=bool(e)and e==ext;rel=good and host[i]==h
        if good and Q['strict'][i]:stats['existing_host']+=int(rel)
        att_ok=rel and R['adj'][i]['text']==' '.join(extra)and scope[-1]<ext[0]
        passed=lex and ((not ext and not e)or att_ok)
        stats.update(location=int(good),role=int(rel),pass_all=int(passed),core_ok=int(lex),false_add=int(bool(e) and not ext),pass_ext=int(passed and bool(ext)))
        success[-1]=bool(passed)
        if sel[i] and not Q['strict'][i]:cases.append((i,' '.join(words+extra),R['full'][i],h,int(host[i]),bool(passed)))
        if att_ok and lex:rep.append(i)
    return stats,cases,rep,np.array(success)

def updated(name,mode='context_real_gate',source='orient_real',decoded=None):
    refs,docs,o=panel(name);P=dict(**ar(1299,name),orient_real=ar(1295,name+"_host")["score"])
    R=ob(1295,name);Z=ar(1294,name+'_trusted_packet');A=ar(1294,name+'_trusted_audit');Q=ar(1294,name+'_trusted_scene')
    pred={tuple(g):i for i,g in enumerate(A['h'])}
    sel=Q['strict']if mode=='old'else P[mode]
    host=np.where(P[source]>=0,1,2)
    stats=Counter();cases=[];rep=[];success=[]
    for g,att,scope,words,whole,n,ext,h,extra in refs:
        i=pred.get(tuple(g));stats['n']+=1;success.append(False)
        if i is None:continue
        l,r=Z['offset'][i:i+2];site=A['site'][l:r]
        norm=R['normal'];order=norm['order'][i]
        ok=dict(zip(site,Z['kind'][l:r]))==att and site[order].tolist()==scope
        core=norm['out'][i] if decoded is None else decoded[i]
        lex=ok and bool(core)and list(map(normalize,core.split()))==list(map(normalize,words))
        e=[int(z)for z in A['adj'][i]if z>=0]if sel[i] else []
        good=bool(e)and e==ext;rel=good and host[i]==h
        if good and Q['strict'][i]:stats['existing_host']+=int(rel)
        att_ok=rel and R['adj'][i]['text']==' '.join(extra)and scope[-1]<ext[0]
        passed=lex and ((not ext and not e)or att_ok)
        stats.update(location=int(good),role=int(rel),pass_all=int(passed),core_ok=int(lex),false_add=int(bool(e) and not ext),pass_ext=int(passed and bool(ext)))
        success[-1]=bool(passed)
        if sel[i] and not Q['strict'][i]:cases.append((i,' '.join(words+extra),R['plain'][i],h,int(host[i]),bool(passed)))
        if att_ok and lex:rep.append(i)
    return stats,cases,rep,np.array(success)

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
def webs(name):
    blocks=front_audit(name);refs,docs,o=panel(name)
    expected={}
    for g,att,scope,words,whole,length,ext,h,extra in refs:
        s,u,v,t=g;l=o[s];b=blocks[s]
        if not u<v<t:continue
        for i,x in enumerate(b):
            if x[7]!='obl' or int(x[6])-1+l!=v or not i+1<u-l or b[i+1][1]!=',':continue
            if x[4] not in ('NN','NNS','NNP','NNPS','PRP'):continue
            dep=[j for j,y in enumerate(b)if y[6]==x[0] and y[7]!='punct']
            if len(dep)not in (1,2) or dep!=list(range(i-len(dep),i)):continue
            if [b[z][7]for z in dep]not in (['case'],['case','det']):continue
            if b[dep[0]][4]not in ('IN','TO') or (len(dep)>1 and b[dep[1]][4]!='DT'):continue
            if any(y[7]!='punct'and int(y[6])-1 in dep for y in b):continue
            # Target the nearest preposed phrase ending before the subject, and allow for subject modifiers.
            if any(t[4]not in ('DT','JJ','CD','PRP$') for t in b[i+2:u-l]):continue
            expected[tuple(g)]=[j+l for j in dep+[i]]
    return expected,blocks

def controlled(input_id,enc,dec,name):
    S=ob(input_id,'source');G=ob(input_id,'reference')
    stem=name+'_trusted_';A=ar(enc,stem+'audit');Z=ar(enc,stem+'packet');Q=ar(enc,stem+'scene');o=A['o'];D=ob(dec,name)
    cls=np.asarray(ob(1094,'grammar')['tags'])[A['tags']]
    assert np.array_equal(o,np.r_[0,np.cumsum(list(map(len,S)))])
    pred={tuple(g):i for i,g in enumerate(A['h'])};assert len(pred)==len(A['h'])
    st=Counter();pairs=defaultdict(list);errs=[];by=defaultdict(Counter)
    for i,(e,)in enumerate(G):
        m=e['mode'];head=e['head'];tail=e['tail']
        core=' '.join(S[i][head[0]:head[2]+1]).lower();phrase=' '.join(S[i][tail[0]:tail[2]+1]).lower()
        alt=[e['front'],e['relative']]
        assert [u.lower()for u in S[i][:-1]]==alt[m-1]
        j=pred.get((i,*(o[i]+np.array(head))))
        ok=dict(total=True,heads=j is not None)
        if j is not None:
            l,r=Z['offset'][j:j+2]
            ok.update(sites=sorted((A['site'][l:r]-o[i]).tolist())==list(range(head[0],head[2]+1)), 
                    place=(A['adj'][j]-o[i]).tolist()==tail,role=int(Q['role'][j])==m and bool(Q['strict'][j]),
                    core=D['mute'][j]==core,phrase=D['adj'][j]['text']==phrase,normal=D['plain'][j]==' '.join(alt[m-1]),
                    intervened=D['flip'][j]==' '.join(alt[2-m]))
            ok['resolved']=all(ok.values())
        pairs[e['group']].append((i,j,ok))
        for t,u in ok.items():
            st[t]+=int(u)
            for key in ['mode','plural','neg']:by[key+str(e.get(key,0))][t]+=int(u)
        if not ok.get('resolved'):
            errs.append((i,' '.join(S[i]),' '.join(cls[o[i]:o[i+1]]),D['plain'][j]if j is not None else None,[k for k in ok if not ok[k]]))
    d=Counter()
    for ps in pairs.values():
        (i,a,left),(k,b,right)=ps
        assert G[i][0]['mode']!=G[k][0]['mode'] and G[i][0]['front']==G[k][0]['front'] and G[i][0]['relative']==G[k][0]['relative']
        d['pairs']+=1
        if a is None or b is None:continue
        d['both_heads']+=1
        def same(k):
            return np.array_equal(*[Z[k][slice(*Z['offset'][w:w+2])]for w in [a,b]])
        same_pkt=all(same(x) for x in ['kind','P','neg','clitic','scope','backup']) and np.array_equal(Z['modes'][a],Z['modes'][b])
        same_pp=all(np.array_equal(Q[x][a],Q[x][b])for x in ['P','live','backup','strict'])
        d['equal_core']+=int(same_pkt);d['equal_pp']+=int(same_pp);d['only_role_changed_in_readout']+=int(same_pkt and same_pp and Q['role'][a]!=Q['role'][b])
        d['both_normal']+=int(left['normal'] and right['normal'])
        d['both_resolved']+=int(left['resolved']and right['resolved'])
        d['both_resolved_same']+=int(same_pkt and same_pp and left['resolved']and right['resolved'])
    return dict(counts=dict(st),extra=len(pred)-st['heads'],groups=dict(d),subgroups={k:dict(v)for k,v in by.items()}),errs

def boundary():
    G=ob(1300,'reference');S=ob(1300,'source');a=ar(1301,'boundary_trusted_audit');q=ar(1301,'boundary_trusted_scene');w=ob(1302,'boundary');keep=ar(1301,'gate')
    pred={tuple(g):i for i,g in enumerate(a['h'])}
    c=Counter();pairs=defaultdict(list);bad=[]
    for i,e in enumerate(G):
        row=S[i]
        t=v=a['o'][i];x=pred.get((i,*(v+np.array(e['head']))))
        tag='yes' if e['positive'] else 'no'
        assert e['core']==' '.join(row[e['head'][0]:-1]).lower()
        assert e['phrase']==' '.join(row[row.index(',')-3:row.index(',')]).lower()
        assert e['positive']==(row.index(',')==3)
        gold=(e['phrase']+' , ' if e['positive'] else '')+e['core']
        c[tag]+=1
        pairs[e['pair']].append([x is not None and w[k][x]==gold for k in ['before','plain']])
        if x is None:bad.append([i,tag,None]);continue
        c[tag+'_head']+=1
        c[tag+'_core']+=int(w['normal']['out'][x]==e['core'])
        for k,l in [('plain','accept'),('before','front')]:
            c[tag+'_'+k]+=int(w[k][x]==gold)
            c[tag+'_'+k+'_attached']+=int(keep[l][x])
        if w['plain'][x]!=gold:bad.append([i,tag,w['plain'][x],gold])
    c['pair_n']=len(pairs);c['events']=len(pred);c['pairs_before'],c['pairs_after']=np.asarray(list(pairs.values())).all(1).sum(0).tolist()
    return dict(c),bad
def times(sid,enc,dec,name="time"):
    gold=ob(sid,'reference');source=ob(sid,'source');a=ar(enc,name+'_trusted_audit')
    Q=ar(enc,name+'_amount');D=ob(dec,name);Z=ar(enc,name+'_trusted_packet')
    pred={tuple(g):i for i,g in enumerate(a['h'])}
    count=Counter();errors=[];group=defaultdict(list)
    for i,e in enumerate(gold):
        expected=e['frame']+' , '+e['core']
        assert expected==' '.join(source[i][:-1]).lower()
        j=pred.get((i,*(a['o'][i]+np.array(e['head']))))
        count['n']+=1
        passed=j is not None and D['full'][j]==expected
        group[e['group']].append(passed)
        if j is None:errors.append([i,expected,None]);continue
        u,v=Z['offset'][j:j+2]
        count['heads']+=1
        count['full']+=int(passed)
        count['core']+=int(D['core'][j]==e['core'])
        count['kept']+=int(Q['live'][j]);count['duplicated']+=int(any(m-a['o'][i]<5 for m in a['site'][u:v]))
        count['phrase']+=int(D['phrases'][j]==' '.join(e['frame'].split()[2:]))
        count['amount']+=int(D['amounts'][j]==e['frame'].split()[:2])
        other=gold[a['h'][j-1,0]]['frame'].split()[:2]
        change=other!=e['frame'].split()[:2]
        cycled=' '.join(other+expected.split()[2:])
        count['changed']+=int(change)
        count['cycle_ok']+=int(change and D['cycle'][j]==cycled)
        if not passed:errors.append([i,expected,D['full'][j]])
    count['sets']=len(group);count['all_four']=sum(all(v) for v in group.values())
    count['outputs']=len(a['h'])
    return dict(count),errors

guard()
scores=dict(web={},paired={},temporal={},boundary={},fit=ob(1284,'fit'),syntax=ob(1288,'report'))
errors={}
for name in ['dev','transfer']:
    expected,blocks=webs(name)
    old=score(name,'old')[-1]
    data={}
    for arm in ['old','syntax_real_gate','local_real_gate','context_real_gate','context_zero_gate','context_shuffle_gate','cyclic_context_real_gate','raw','post','accept']:
        r,*_,hits=updated(name,'old'if arm=='raw'else arm) if arm in ('raw','post','accept')else score(name,arm)
        data[arm]=dict(r,gains=int((hits&~old).sum()),losses=int((~hits&old).sum()))
    data['rich']=dict(score(name,'context_real_gate','rich_real')[0])
    a=ar(1294,name+'_trusted_audit');f=ar(1299,name);q=ar(1294,name+'_trusted_scene')
    h=ar(1304,name+'_amount');r=ob(1305,name)
    m=Counter()
    for i in np.flatnonzero(f['front']):
        j,s,v,t=a['h'][i];l=a['o'][j]
        p,d,u=a['adj'][i]
        b=blocks[j];arc=b[u-l]
        match=(int(arc[6])+l-1==v and arc[7]=='obl'and b[p-l][7]=='case'and int(b[p-l][6])+l-1==u)
        for label,keep in [('raw',True),('linked',f['accept'][i])]:
            if keep:
                m[label]+=1;m[label+'_governor']+=int(match)
                m[label+'_strict_event_and_phrase']+=int(expected.get(tuple(a['h'][i]))==[int(k)for k in (p,d,u)if k>=0])
        if h['live'][i]:
            goal=' '.join(x[1].lower()for x in b[p-l-2:u-l+1])
            got=' '.join(r['amounts'][i]+[r['phrases'][i]])
            assert goal==got
            m['amount_preserved']+=1;m['entire_output']+=int(bool(r['full'][i]))
    data['front']=dict(m,eligible=len(expected))
    scores['web'][name]=data
    guard()
for sid,enc,dec,name in [(1286,1289,1290,'extended'),(1291,1292,1293,'future'),(1291,1294,1295,'repair'),(1296,1297,1298,'novel')]:
    scores['paired'][name],errors[name]=controlled(sid,enc,dec,name)
    if name!='future':assert ar(1299,name)['accept'].all()
    guard()
a=ar(1287,'original_trusted_audit');z=ar(1287,'original_trusted_packet');q=ar(1287,'original_trusted_scene')
G=ob(1286,'reference');n=0
for j,(s,u,v,b)in enumerate(a['h']):
    o=a['o'][s]
    assert [int(k-o)for k in [u,v,b]]==G[s][0]['head']
    l,r=z['offset'][j:j+2];n+=int(sorted(a['site'][l:r].tolist())==list(range(u,b+1)))
scores['baseline']=dict(total=len(G),heads=len(a['h']),core=n,candidates=int(q['live'][:,0].sum()))
scores['boundary'],errors['boundary']=boundary()
for sid,enc,key in [(1303,1304,'time'),(1303,1306,'time'),(1308,1309,'time'),(1308,1312,'time'),(1311,1312,'ahead'),(1308,1314,'time'),(1311,1314,'ahead')]:
    k=str(enc)+'_'+key
    scores['temporal'][k],errors[k]=times(sid,enc,enc+1,key)
    if enc==1314:
        a=ar(enc,key+'_trusted_audit');starts=a['o'][:-1]
        for l,r in zip(starts,a['o'][1:]):
            for j in [1,4]:
                seenpath=set()
                while j!=-1:
                    assert j not in seenpath and 0<=j<r-l
                    seenpath.add(j)
                    j=int(a['parent'][l+j])
    guard()
sources={f.name:sha(f)for f in Path('scripts').glob('*_ed_v1*.py')if re.search(r'_ed_v(128[4-9]|129[0-9]|130[0-9]|131[0-6])\.py$',f.name)}
print(len(sources),len(seen),scores['baseline'],scores['boundary'],scores['temporal'])
print({n:w['front']for n,w in scores['web'].items()})
guard()
E.mkdir()
write('scores',scores)
write('verification',checks)
write('errors',errors)
write('verified',dict(sources=sources,pins={p.name:sha(p)for p in E.glob('*.json')},checked=len(seen),terminal=list(checks)))
print(sha(E/'verified.json'),sha(E/'scores.json'))
