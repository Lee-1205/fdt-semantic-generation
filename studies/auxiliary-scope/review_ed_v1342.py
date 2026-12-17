"""V1342. Audit observed EWT event records, paired inflections and fresh auxiliary scope from saved artifacts only."""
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
E=Path('../outputs/FDT_AUXILIARY_SCOPE_20261217_evidence')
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
for i in range(1317,1342):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))
for i in (1319,1321,1324,1327,1329,1332,1335,1337,1340,1341):
    assert not any(x in file for file in ob(i,'proposal')['files']for x in ('source.json','words.json','audit.npz','reference.json','targets.npz','score.npz','conllu','offset_check','sites.json'))
for i in (1318,1320,1323,1326,1328,1331,1334,1336,1339):
    assert not any(x in file for file in ob(i,'proposal')['files']for x in ('reference.json','targets.npz','score.npz','conllu','sites.json'))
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
def web(name,enc=None):
    revised=enc is not None
    if not revised:enc=1294
    dec=enc+1
    refs,docs,o=panel(name);front=front_audit(name)
    a=ar(enc,name+'_trusted_audit');scene=ar(enc,name+'_trusted_scene')
    z=ar(enc,name+'_semantic')if revised else ar(1320,name+'_packet');raw=ar(enc,name+'_trusted_packet')
    post=(ar(enc,name+'_accept') if revised else ar(1299,name))['post'];host=np.where(ar(dec,name+'_host')['score']>=0,1,2)
    old=ob(1295,name);first=ob(1319,name);after=ob(1321,name)
    arms=dict(old=old['normal'],first=first['plain'],final=after['plain'],flat=after['flat'],expanded=after['expanded'])
    if revised:
        old=ob(dec,name+'_adj');after=ob(dec,name);arms=dict(no_level=after['no_level'],final=after['plain'],flat=after['flat'],expanded=after['expanded'])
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
            state=raw if arm in ('old','first') else z
            polarity=all(state['neg'][j+l] for j,k in enumerate(site) if k in att and att[k]==15 and front[s][k-o[s]][2].lower()=='not')
            expanded=ordered and tokens==long and polarity
            score[arm]=dict(same=spell and adjunct,exact=strict and adjunct,norm=normal and adjunct and polarity,long=expanded and adjunct,core=spell,polarity=polarity)
            decoded[arm]=out
            if revised and arm=='final':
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
def paired(name,encoder=1323,decoder=1324):
    refs={};ofs={};index={};cache={};labels={}
    for n in ('dev','transfer'):
        refs[n],_,ofs[n]=panel(n);labels[n]=front_audit(n)
        for v in refs[n]:index.setdefault((n,v[0][0]),[]).append(v)
    z=ar(encoder,name+'_semantic');a=ar(encoder,name+'_trusted_audit');d=ob(decoder,name)
    if encoder>=1326:z['level']=ar(encoder,name+'_operator')['level']
    sites=ob(1322,'sites');src=ob(1322,'source')
    assert np.array_equal(np.diff(a['o']),list(map(len,src)))
    pred={tuple(g):i for i,g in enumerate(a['h'])}
    def span(i):
        l,r=z['offset'][i:i+2];return slice(l,r)
    def arrays(i):
        return {k:v[i]if k=='modes'else v[span(i)]for k,v in z.items()if k!='offset'}
    def match(i,j):
        x,y=arrays(i),arrays(j);return [k for k in x if not np.array_equal(x[k],y[k])]
    result=Counter();samples=[];counts=Counter();sent=set();F=[]
    for t,(n,s,j,x,y,q) in enumerate(sites):
        o=ofs[n][s];u=o+j
        for g,att,scope,w,*_ in index.get((n,s),[]):
            if att.get(u)!=13 or g[1]!=u-1 or g[2]<=u:continue
            sent.add((n,s));seq=[];passed=[];targets=[];inds=[];hit=[];pol=[];outputs=[];valid=[]
            for k in range(4):
                row=4*t+k;left=a['o'][row]
                def move(h):return left+h-o+int(k==3 and h>u)
                h0=[row]+[move(h)for h in g[1:]];arc={move(h):v for h,v in att.items()}
                if k==3:arc[move(u)+1]=15
                target=' '.join(src[row][int(h-left)].lower()for h in sorted(arc));targets.append(target)
                i=pred.get(tuple(h0));inds.append(i);hit.append(i is not None)
                ok=False;ng=False;words={}
                if i is not None:
                    ss=span(i);at=a['site'][ss]
                    ok=dict(zip(at,z['kind'][ss]))==arc and at[d['plain']['order'][i]].tolist()==sorted(arc)
                    ng=k==3 and any(z['neg'][ix] and a['site'][ix]==move(u)+1 for ix in range(ss.start,ss.stop))
                    words={b:d[b]['out'][i] for b in ['plain','silent','shift','expanded']}
                outputs.append(words);valid.append(ok);pol.append(ng)
                passed.append(bool(ok and words.get('plain')==target and (k!=3 or ng)))
            both=hit[0]and hit[1];stable=both and valid[0]and valid[1] and not match(inds[0],inds[1])
            manual=valid[0] and outputs[0].get('shift')==targets[2] and outputs[0].get('expanded')==targets[0]
            spelling=valid[1]and outputs[1].get('silent')==targets[0]and passed[1]
            metrics=dict(n=1,long_head=hit[0],short_head=hit[1],head_pair=both,struct_pair=all(valid[:2]),same_packet=stable,
               long_ok=passed[0],short_ok=passed[1],pair_ok=all(passed[:2]),tense_ok=passed[2],neg_ok=passed[3],neg_flag=pol[3],
               shift_pair=passed[0]and passed[2],neg_pair=passed[0]and passed[3],intervention=manual,style=spelling,
               four=all(passed),strict=all(passed)and stable and manual and spelling)
            counts[x]+=1;result.update({f:int(v)for f,v in metrics.items()})
            samples.append(dict(location=[t,n,s,j],ids=inds,targets=targets,outputs=outputs,metrics={f:int(v)for f,v in metrics.items()},diff=match(inds[0],inds[1])if both else None))
    return dict(summary=result,counts=counts,sentences=len(sent)),samples
def fresh(enc=1331,dec=1332,sid=1330,name="fresh"):
    src=ob(sid,'source');ref=ob(sid,'reference');a=ar(enc,name+'_trusted_audit');z=ar(enc,name+'_semantic');d=ob(dec,name)
    pred={tuple(g):i for i,g in enumerate(a['h'])};score=defaultdict(Counter);rows={};fail=[]
    lev=ar(enc,name+'_operator')['level']
    assert len(pred)==len(a['h']) and np.array_equal(a['o'][1:]-a['o'][:-1],list(map(len,src)))
    for s,h in enumerate(ref):
        c=h['group'];kind=c[0]
        for j,e in enumerate(h['events']):
            row=tuple(c+[j]);u=a['o'][s];q=tuple([s]+[u+r for r in e['head']])
            target=' '.join(src[s][r].lower() for r in e['core'])
            valid=False;emit='';idx=pred.get(q);hits=score[kind];hits['n']+=1
            if idx is not None:
                hits['heads']+=1
                l,r=z['offset'][idx:idx+2];site=a['site'][l:r];m=z['neg'][l:r]
                valid=sorted((site-u).tolist())==e['core'] and np.array_equal(m,[src[s][k-u]=='not' for k in site])
                emit=d['plain']['out'][idx];hits['scope']+=int(valid)
                hits['operator']+=int(bool(np.any(lev[l:r])))
                hits['legacy_order']+=int(valid and d['no_level']['out'][idx]==target)
            ok=bool(valid and emit==target);hits['ok']+=int(ok)
            rows[row]=(ok,idx,target,emit)
            if not ok:fail.append([row,s,idx,target,emit])
    pairs=Counter()
    def eq(i,j):
        a,b=z['offset'][i:i+2];l,r=z['offset'][j:j+2]
        return all(np.array_equal(v[a:b],v[l:r])for k,v in z.items()if k not in ('offset','modes')) and np.array_equal(z['modes'][i],z['modes'][j])
    for key,(ok,i,t,e) in rows.items():
        kind=key[0]
        if kind=='role' and key[3]==0:
            peer=rows[(*key[:3],1,*key[4:])]
            pairs['reverse']+=int(ok and peer[0] and e!=peer[3]);pairs['reverse_n']+=1
        if kind=='operator'and key[4]==1:
            peer=rows[(*key[:4],2,0)];pairs['depth_n']+=1
            if i is not None and peer[1]is not None:
                pairs['same_without_level']+=int(eq(i,peer[1]))
                pairs['same_output_without_level']+=int(bool(d['no_level']['out'][i]) and d['no_level']['out'][i]==d['no_level']['out'][peer[1]])
                assert lev[z['offset'][i]:z['offset'][i+1]].max()==2 and lev[z['offset'][peer[1]]:z['offset'][peer[1]+1]].max()==3
                pairs['switch']+=int(ok and peer[0]and d['reverse_level']['out'][i]==peer[2] and eq(i,peer[1]))
            pairs['depth']+=int(ok and peer[0])
        if kind=='long':
            peer=rows['alone',key[1],key[2],0];assert t==peer[2]
            pairs['both']+=int(ok and peer[0]);pairs['both_n']+=1
            if i is not None and peer[1] is not None:
                pairs['same_in_context']+=int(eq(i,peer[1]) and np.array_equal(lev[z['offset'][i]:z['offset'][i+1]],lev[z['offset'][peer[1]]:z['offset'][peer[1]+1]]))
    return dict(group=dict(score),pair=pairs,predictions=len(pred),unmatched=len(pred)-sum(x['heads']for x in score.values()),longest=max(map(len,src))),fail
def intervene():
    z=ar(1339,'fresh_semantic');h=ar(1339,'fresh_trusted_audit')
    y=ob(1340,'fresh')['plain'];swap=ob(1341,'swap');erase=ob(1341,'erase')
    donor=ar(1341,'change')['donor']
    assert not z['backup'].any()
    assert np.array_equal(z['P'][:,192:],z['P'][donor,192:])
    refs=ob(1338,'reference');src=ob(1338,'source')
    result=Counter()
    lookup={tuple(g):i for i,g in enumerate(h['h'])}
    for j,row in enumerate(refs):
        for e in row['events']:
            i=lookup[tuple([j]+[h['o'][j]+p for p in e['head']])]
            l,r=z['offset'][i:i+2];order=y['order'][i]
            t=[src[j][p].lower()for p in e['core']]
            assert ' '.join(t)==y['out'][i]
            who='quantity' if any(k in ('six','seven')for k in t)else 'actor'
            if who=='quantity':
                t=[{'six':'seven','seven':'six'}.get(x,x)for x in t]
            else:
                t[0],t[-1]=t[-1],t[0]
            assert swap['order'][i]==order
            result[who]+=1;result[who+'_match']+=int(swap['out'][i]==' '.join(t) and swap['out'][i]!=y['out'][i])
            result['erased_empty']+=int(erase['out'][i]is None)
    return result
def anchor_check():
    roots=ob(1096,'roots');c=ar(1165,'codes')
    B=ar(1113,'bank')['B']
    assert B.shape==(1024,192)
    a,m=c['address'],c['mass'].astype('f')
    assert a.shape==m.shape==(14097,24) and (m>=0).all()
    U=[]
    for l in range(0,len(a),256):
        guard();A=a[l:l+256];r=np.einsum('ij,ijk->ik',m[l:l+256],B[A])
        U.append(r/np.maximum(1.e-7,np.linalg.norm(r,axis=1,keepdims=True)))
    M=np.concatenate(U)
    packet=ar(1339,'fresh_semantic')
    V=np.unique(packet['P'][:,:192],axis=0)
    nearest=(V@M.T).argmax(1)
    assert np.allclose(V,M[nearest],rtol=0,atol=1.e-6)
    mass=np.bincount(a.ravel(),weights=m.ravel().astype('d')**2,minlength=1024)
    prob=mass[mass>0]/mass.sum()
    eff=float(np.exp(-np.sum(prob*np.log(prob))))
    pairs={}
    for x,y in [('six','seven'),('aeolus','zeus'),('will','would'),('count','watch')]:
        j,k=roots.index(x),roots.index(y)
        assert j in nearest and k in nearest
        pairs[x+'_'+y]=dict(dot=float(M[j]@M[k]),shared=sorted(set(a[j].tolist())&set(a[k].tolist())))
    return dict(catalog=len(a),nonempty=int((m>0).any(1).sum()),active=int((mass>0).sum()),
        mass_effective=eff,observed=len(nearest),active_subset=len(np.unique(a[nearest][m[nearest]>0])),
        minimum_slots=int((m[nearest]>0).sum(1).min()),pairs=pairs)
scores=dict(anchors=anchor_check(),web={},pairs={},authored={},intervention=intervene(),aux_train=ob(1317,'report'),links=ob(1325,'link'),negation=ob(1320,'report'),editing=ob(1322,'report'))
errors={}
for name in ('dev','transfer'):
    guard()
    saved={}
    for v in (None,1326,1328,1336):
        key=str(v or 1320)
        x,detail=web(name,v);saved[key]=x
        errors[key+'_'+name]=detail
        if v is None:
            ref=detail['passed']
            continue
        new=detail['passed']
        for k,q in [('old_same','final_same'),('final_same','final_same'),('old_norm','expanded_norm')]:
            b=set(ref[k]);a=set(new[q]);x['shift'][k+'_wins']=len(a-b);x['shift'][k+'_losses']=len(b-a)
        assert x['metrics']['final_same']+sum(x['summary'][k]for k in ('miss','bound','word','order','adjunct'))==len(panel(name)[0])
    assert saved['1328']==saved['1336'] and ob(1329,name)==ob(1337,name)
    for u in ('_trusted_audit','_semantic','_style','_operator','_accept'):
        b=ar(1336,name+u)
        for k,x in ar(1328,name+u).items():assert np.array_equal(x,b[k])
    scores['web'][name]=saved
for k,n,i in [('late','late',1323),('early','early',1323),('joint','pair',1326),('local','pair',1328)]:
    guard();scores['pairs'][k],errors[k]=paired(n,i,i+1)
for enc,src,name in [(1331,1330,'fresh'),(1334,1330,'fresh'),(1334,1333,'held'),(1336,1330,'fresh'),(1336,1333,'held'),(1339,1338,'fresh')]:
    guard();k=str(enc)+'_'+name
    scores['authored'][k],errors[k]=fresh(enc,enc+1,src,name)
    scores['authored'][k]['diag']=ob(enc,'report').get(name+'_diag')
sources={f.name:sha(f)for f in Path('scripts').glob('*_ed_v1*.py')if re.search(r'_ed_v(131[789]|132[0-9]|133[0-9]|134[0-2])\.py$',f.name)}
print(len(sources),len(seen),len(checks),sum(x['report']['calls']for x in checks.values()),min(x['report']['min_free']for x in checks.values())/2**30)
print(scores['intervention'],scores['anchors'])
for n,v in scores['web'].items():print(n,v['1336'])
print([x['summary']['strict']for x in scores['pairs'].values()])
print([(k,v['group']['long']['ok'])for k,v in scores['authored'].items()])
guard()
E.mkdir()
write('scores',scores)
write('verification',checks)
write('errors',errors)
write('verified',dict(sources=sources,pins={p.name:sha(p)for p in E.glob('*.json')},checked=len(seen),terminal=list(checks)))
print(sha(E/'verified.json'),sha(E/'scores.json'))