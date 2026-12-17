"""V1353. Isolate web and triplet comparison names. Audit matched role learning, independent readout and component attribution."""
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
E=Path('../outputs/FDT_ROLE_CONTEXT_20261217_evidence')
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
for i in range(1344,1352):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))
for i in (1345,1347,1349):
    assert not any(x in file for file in ob(i,'proposal')['files']for x in ('source.json','words.json','audit.npz','reference.json','targets.npz','score.npz','conllu','offset_check','sites.json'))
for i in (1344,1346,1348):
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
                pairs['switch']+=int(ok and peer[0]and d['reverse_level']['out'][i]==peer[2] and eq(i,peer[1]))
            pairs['depth']+=int(ok and peer[0])
        if kind=='long':
            peer=rows['alone',key[1],key[2],0];assert t==peer[2]
            pairs['both']+=int(ok and peer[0]);pairs['both_n']+=1
            if i is not None and peer[1] is not None:
                pairs['same_in_context']+=int(eq(i,peer[1]) and np.array_equal(lev[z['offset'][i]:z['offset'][i+1]],lev[z['offset'][peer[1]]:z['offset'][peer[1]+1]]))
    return dict(group=dict(score),pair=pairs,predictions=len(pred),unmatched=len(pred)-sum(x['heads']for x in score.values()),longest=max(map(len,src))),fail

methods={'base':1336,'partial':1344,'null':1346,'routed':1348}
def web_compare():
    w={};ctrl={};log={}
    for m,enc in methods.items():
        t=Counter();match=set();success=set();use=set();out={}
        for name in ['dev','transfer']:
            guard();u,v=web(name,enc)
            t.update(u['summary']);t.update({k:n for k,n in u['metrics'].items() if k.startswith('final_')})
            match|={(name,*g) for g in v['passed']['final_same']}
            use|={(name,*g) for g in ar(enc,name+'_trusted_audit')['h']}
            out[name]={**u['summary'],'ok':u['metrics']['final_same']}
            log[m+'_'+name]=v['errors']
        if m=='base':origin=match;det=use
        w[m]=dict(total=t,by=out,gain=len(match-origin),loss=len(origin-match),both=len(match&origin),new=len(use-det),discarded=len(det-use))
        if m!='base':
            for sid,n in [(1338,'fresh'),(1333,'held')]:
                a,b=fresh(enc,enc+1,sid,n);ctrl[m+'_'+n]=a;log[m+'_'+n]=b
    return w,ctrl,log

def audit(name,enc):
    a=ar(enc,name+'_trusted_audit');s=ar(enc,name+'_scores');b=web(name,enc)[1];refs,_,_=panel(name)
    gset={q[0][2]:tuple(q[0])for q in refs}
    good=set(b['passed']['final_same'])
    err={tuple(q['g']):q['failure']for q in b['errors']}
    m={g[2]:tuple(g)for g in a['h']};assert len(m)==len(a['h'])
    def step(v,g):
        if v not in m:return 'absent'
        if m[v]!=g:return 'argument'
        return 'ok'if g in good else err[g]
    return gset,m,{v:step(v,g)for v,g in gset.items()},s
def change():
    out={};total=defaultdict(Counter)
    for n in ('dev','transfer'):
        w=[audit(n,e)for e in methods.values()]
        gset,m,y,s=w[0]
        for k,(_,p,r,a) in zip(('partial','null'),w[1:]):
            for v in gset:
                if r[v]!=y[v]:
                    if y[v]=='ok':total[k+'_loss'][r[v]]+=1
                    if r[v]=='ok':total[k+'_gain'][y[v]]+=1
        for v in w[2][1]:
            if v in m:continue
            q=w[2][1][v]
            agree=w[1][1].get(v)==q
            for c,ok in [('all',True),('two',agree),('base_positive',agree and s['old'][v]>=0),('base_F',agree and s['agree'][v]),('bilateral',agree and w[2][3]['agree'][v]and w[1][3]['agree'][v])]:
                if ok:total['extra_'+c][w[2][2].get(v,'spur')]+=1
    return total

def table():
    from read_ed_v1147 import binding
    result={}
    for arm in ('tree','partial','null'):
        path=Path('runs/ed_v1146_dec17/tree.npz')if arm=='tree'else Path('runs/ed_v1343_dec17/'+arm+'.npz')
        assert sha(path)==read(path.parent/'result.json')['exports'][path.name]
        pack=dict(np.load(path,allow_pickle=False));guard()
        metrics=defaultdict(Counter)
        for n in ('dev','transfer'):
            o=ar(1145,n)['o'];gold=set(map(tuple,ar(1124,n)['h']));goldv={h[2]for h in gold}
            for condition in ['normal','noP','noC','rotateC']+(['presence']if arm=='null'else[]):
                t=n+'_'+('normal'if condition=='presence'else condition)+'_'
                a={k:pack[t+k]for k in ['logit','scores','indices']}
                if condition=='presence':
                    a['logit']=np.where(np.min(pack[t+'present'],axis=1)>0,a['logit'],-100)
                h=set(map(tuple,binding(a,o)))
                if arm=='tree':assert h==set(map(tuple,ar(1148,n)[arm+'_'+condition]))
                correct=h&gold
                v={g[2]for g in h}
                assert len(v)==len(h)
                metrics[condition].update(dict(pred=len(h),correct=len(correct),miss=len(goldv-v),extra=len(v-goldv),wrong=len(v&goldv)-len(correct)))
        result[arm]=dict(metrics)
    return result

def check_train():
    import torch
    from shard_ed_v747 import state_sha
    torch.set_num_threads(2)
    root=Path('runs/ed_v1343_dec17')
    plan=read(root/'plan.json');result=read(root/'result.json')
    f=read(root/'final_status.json');s=read(root/'root_terminal_native.json')
    assert f['status']=='COMPLETE' and f['exit_code']==s['ownerExit']==0 and f['actual']['identity_verified']
    assert not s['remaining'] and f['exit']['all_owned_processes_gone']and f['launches']==1 and not f['exit']['proxy_exit_code']
    chain=[s['ownerProxy'],f['owner_pid'],f['worker_proxy_pid'],int(f['actual']['ProcessId'])]
    assert set(map(int,s['seen']))==set(chain)
    for l,pid in enumerate(chain):
        info=s['seen'][str(pid)]
        if l:assert int(info['ParentProcessId'])==chain[l-1]
        assert ('supervise'if l<2 else 'run')+'_ed_v1343_gpu.py'in info['CommandLine'] and info['CreationDate']
    assert sha(root/'plan.json')==s['sha']==result['plan_SHA']=='96f466fb3c8673a4bac409d98dd938d938d3aac9a769e072348e07ae131c17ae'
    assert not result['memory']['triggered_drop']and result['seconds']<780
    for k,v in plan['files'].items():guard();assert sha(k)==v;seen[k]=v
    for k,v in result['exports'].items():guard();assert sha(root/k)==v
    pre=ob(1343,'cpu_preflight_owned/final_status')
    assert pre['status']=='CPU_PREFLIGHT_PASS'and pre['exit']['all_owned_processes_gone']and pre['report']['repeat']
    assert sha(art(1343)/'proposal.json')==pre['report']['plan_SHA']==plan['proposal']
    assert sum(result['calls'].values())==4320 and result['updates']==3864 and result['rows']==246744
    assert sum(x.stat().st_size for x in root.glob('*')if x.is_file())<=plan['max_output_bytes']
    baseline=read('runs/ed_v1146_dec17/result.json')
    assert result['seeds']==baseline['seeds']
    packs={}
    for name in ('fit','dev','transfer','swap'):
        a=ar(1145,name)
        packs[name]=[torch.from_numpy(a['X']),torch.from_numpy(a['o']).long()]
    t=ar(1144,'train')['target'].astype('int64');order=torch.from_numpy(ar(1144,'order')['order']).long()
    assert state_sha([torch.from_numpy(t),packs,order])==baseline['frozen']
    labels=np.full((len(t),2),-1,dtype=np.int64)
    o=packs['fit'][1].numpy()
    for l,r in zip(o,o[1:]):
        for j in np.flatnonzero(np.isin(t[l:r,3],[36,40])):
            par=t[l+j,2]
            if par<0 or t[l+par,4]!=15:continue
            col=int(t[l+j,3]==40)
            assert labels[l+par,col]<0
            labels[l+par,col]=j
    assert state_sha([torch.from_numpy(np.column_stack((t,labels))),packs,order])==result['frozen']
    assert ((labels>=0).sum(1)==1).sum()==9504
    assert all(np.array_equal(np.sort(z),np.arange(10281))for z in order.numpy())
    results={}
    for n,arm in enumerate(('partial','null')):
        for u in (483,1932):
            guard()
            v=torch.load(root/(arm+'_'+str(u)+'.pt'),map_location='cpu',weights_only=True)
            assert v['frozen']==result['frozen']and v['plan']==s['sha']and v['arm']==arm and v['phase']=='after_update'
            assert v['attempt']==v['successful']==v['step']==v['cursor']==u and v['completed']==n*1932+u==v['calls']['train']
            assert torch.equal(v['order'],order) and v['rows']==u//161*10281 and v['epoch']==u//161 and not v['accum']and v['scaler']is None
            assert v['gpu'].numel()and v['cpu'].numel()and v['python'] and v['numpy']
            assert set(v['model'])==set(v['ownership'][0]) and len(v['optimizer']['state'])==len(v['model'])
            assert all(torch.isfinite(p).all()for p in v['model'].values())
            assert sum(x.numel()for x in v['model'].values())==668820
            for group,params in zip(v['ownership'],v['optimizer']['param_groups'],strict=True):
                for name,j in zip(group,params['params'],strict=True):
                    state=v['optimizer']['state'][j]
                    assert state['step']==u
                    for a in ('exp_avg','exp_avg_sq'):
                        assert state[a].shape==v['model'][name].shape and torch.isfinite(state[a]).all()
            h=np.array(v['history']).reshape(-1,161,14)
            assert np.isfinite(h).all()and np.all(h[:,:,1]>0)
            assert np.allclose(h.sum(1),result['arms'][arm]['history'][:u//161])
            assert np.all(h[:,:,2:5].sum(1)==[177184,10281,4676])
            assert np.allclose(h[:,:,0],h[:,:,6:]@np.array([4,1,1,.85,.55,.25,1,1]),atol=2.e-6)
            if u==483:early=v['history']
            else:
                assert early==v['history'][:483]
                results[arm]=dict(loss=h[:,:,0].mean(1),grad_max=h[:,:,1].max(),rows=v['rows'],updates=u,parameters=result['arms'][arm]['allocated'])
    assert not torch.cuda.is_initialized()
    checks[1343]=dict(chain=chain,plan=s['sha'],hash={p.name:sha(p)for p in root.glob('*')if p.is_file()},frozen=result['frozen'],preflight=pre['report'],gone=True,exit=0)
    return dict(arms=results,calls=result['calls'],plan=result['plan_SHA'],seconds=result['seconds'],exports=result['exports'],rows=result['rows'],updates=result['updates'],min_ram=int(result['memory']['min_ram']))

def win(d):return np.where(abs(d)<1.e-6,.5,(d>0).astype(float))
def stats(s,keys,groups):
    guard()
    key,s0,inv=np.unique(keys,return_index=True,return_inverse=True)
    y=np.bincount(inv,weights=s)/np.bincount(inv)
    _,g=np.unique(groups[s0],return_inverse=True)
    n=np.bincount(g);tot=np.bincount(g,weights=y)
    sample=np.random.default_rng(1098).integers(0,len(n),size=(2000,len(n)))
    ci=np.percentile(tot[sample].sum(1)/n[sample].sum(1),[2.5,97.5])
    return dict(n=len(s),words=len(key),groups=len(n),mean=float(y.mean()),ci=ci.tolist())
def compare(x,i,j,k):
    a=[]
    for s in range(0,len(i),512):
        guard();d=slice(s,s+512)
        a.extend((x[i[d]]*(x[j[d]]-x[k[d]])).sum(1))
    return win(np.array(a))
def norm(q):return q/np.maximum(1.e-7,np.linalg.norm(q,axis=1,keepdims=True))
def sense():
    b=ar(1350,'context');a=ar(1100,'dev_audit')
    sites=b['sites'];i,j,k=(b[t]for t in ('index','peer','other'))
    X=a['surface'][sites];f=a['family'][sites]
    clean=(f[i]==f[j])&(f[i]==f[k])&(f[i]>=0)
    with np.load(art(1351)/'contrast.npz',allow_pickle=False)as m:
        U,M,C,H,L,R=(m[t][sites].astype('f')for t in ('symmetric','difference','compressed','signed','left','right'))
    Y={}
    def run(name,Z):
        v=compare(norm(Z),i,j,k)
        Y[name]=v
    run('pre',U);run('pre_both',np.column_stack([U,M]));run('post',C);run('post_both',np.column_stack([C,H]))
    run('left_right',np.column_stack([L,R]));run('left',L);run('right',R)
    run('swap',np.column_stack([L,R])[np.random.default_rng(1351).permutation(len(L))])
    Y['delta_LR']=Y['left_right']-Y['post'];Y['delta_M']=Y['post_both']-Y['post']
    Y['delta_pre']=Y['pre_both']-Y['pre'];Y['delta_vs_control']=Y['left_right']-Y['swap']
    Y['prior']=b['prior']
    return {t:[stats(s,X[i],X[i]),stats(s[clean],X[i][clean],X[i][clean])]for t,s in Y.items()}

def attribution():
    t=Counter()
    for n in ('dev','transfer','fresh','held'):
        a,b=(ar(i,n+'_scores')for i in (1344,1348))
        assert all(np.array_equal(a[k],b[k])for k in a)
        old,new=(ar(i,n+'_trusted_audit')for i in (1344,1348))
        assert all(np.array_equal(old[k],new[k])for k in ('o','cuts','tags','h'))
        if n in ('dev','transfer'):
            raw=ar(1348,n+'_before')
            for k in ('rel','parent'):t['changed_'+k]+=int((raw[k]!=raw['old_'+k]).sum())
            v,w=(set(web(n,e)[1]['passed']['final_same'])for e in (1344,1348))
            t['wins']+=len(w-v);t['losses']+=len(v-w)
            t['all_preds']+=len(new['h'])
    return t
def verify_sense():
    scores=ob(1350,'scores')
    x=ar(1350,'families');i=x['index']
    j=ar(900,'split');v=ob(900,'keys')['vocab'];ix={w:k for k,w in enumerate(v)}
    ids=[ix.get(w,1)for w in ob(1096,'roots')]
    tags=j['ix'][ids,0];coarse=j['parent'][tags]
    assert np.all(tags[i]==tags[x['peer']]) and np.all(tags[i]!=tags[x['other']])
    assert np.all(coarse[i]==coarse[x['other']])
    train=ar(1096,'model')['train']
    for k,q in scores['families'].items():
        assert stats(x[k],i,tags[i])==q[0]
        mask=~train[i]
        assert stats(x[k][mask],i[mask],tags[i][mask])==q[1]
    y=ar(1350,'context')
    ids=ar(1100,'dev_audit')['surface'][y['sites']][y['index']]
    for k,q in scores['context'].items():assert stats(y[k],ids,ids)==q
    assert ob(1351,'audit')['different']==0
    return scores
guard()
gpu=check_train()
w,c,err=web_compare()
scores=dict(training=gpu,roles=table(),web=w,authored=c,change=dict(change()),routing=attribution(),geometry=verify_sense(),direction=sense())
guard()
assert not E.exists()
sources={p.name:sha(p) for p in Path('scripts').glob('*_ed_v13*') if p.name!='review_ed_v1352.py' and re.search(r'_ed_v(134[3-9]|135[0-3])(_gpu)?\.(py|ps1)$',p.name)}
assert len(sources)==23,len(sources)
print(scores['routing'],len(sources),len(seen),[w[k]['total']['final_same']for k in w])
print(sum(x['report']['calls']for i,x in checks.items() if i!=1343))
print(min(x['report']['min_free']for i,x in checks.items() if i!=1343)/2**30)
if sys.argv[1:]==['--write']:
    E.mkdir()
    write('scores',scores);write('verification',checks);write('errors',err)
    write('verified',dict(sources=sources,pins={p.name:sha(p)for p in E.glob('*.json')},checked=len(seen),terminal=list(checks)))
    print(sha(E/'verified.json'),sha(E/'scores.json'))