from pathlib import Path
import os,time,shutil,json,hashlib,collections
assert __debug__
from ed_memory_v576 import Watch
w=Watch();w.check(True);start=time.monotonic()
def guard():
    w.check();assert time.monotonic()-start<110 and shutil.disk_usage('.').free>110*2**30
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as fp:
        for q in iter(lambda:fp.read(2**20),b''):h.update(q)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_bytes().decode('utf-8-sig'))
def a(v):return Path(f'research/artifacts/ed_v{v}_dec16')
def d(v):return Path(f'runs/ed_v{v}_dec16')
for v in [829,830,832,834,836,837]:
    end=read(d(v)/'final_status.json');native=read(d(v)/'root_terminal_native.json')
    assert end['exit']['all_owned_processes_gone']and end['status']=='COMPLETE'and not native['remaining']and len(native['seen'])==4
    r=read(d(v)/'result.json');assert r['plan_SHA']==native['sha']==sha(d(v)/'plan.json')
    for name,pin in r['exports'].items():guard();assert sha(d(v)/name)==pin
import numpy as np
from data_ed_v779 import tokenizer
tok=tokenizer()
assert sha(a(828)/'gold.json')=='6c0520a7de3935743775db4627d83b45a438d37115ed29b8f91b128650599943'
gold=read(a(828)/'gold.json');ids=read(a(828)/'inputs.json')
ofs=np.cumsum([0]+list(map(len,ids)))
ref=[tok.encode_ordinary(t[2])for t in gold]
assert len(ref)==1040 and len(set(t[1]for t in gold))==1040
for i,(k,s,t,word,loc,subs,tag)in enumerate(gold):
    assert tok.decode(ids[i])==s and len(ids[i])==len(ref[i])
    assert loc==[j for j,(u,y)in enumerate(zip(ids[i],ref[i]))if u!=y]
    assert all(tok.decode([ref[i][q]]).strip()==target for q,target in zip(loc,subs))
    if i%2 and i>=880:assert sorted(ids[i])==sorted(ids[i-1])
    if i%2 and i<880:assert loc==gold[i-1][4] and ids[i][loc[0]]==ids[i-1][loc[0]]
def score_word(z,arm):
    pred=z['pred'];assert len(pred)==ofs[-1] and np.isfinite(z['packet']).all()
    rows=[];groups=collections.defaultdict(collections.Counter)
    for i,(g,s,t,word,loc,subs,tag)in enumerate(gold):
        valid=np.isin(np.arange(len(ids[i])),loc)
        po=pred[ofs[i]:ofs[i+1]]
        hits=po==ref[i]
        changed=z['gate'][ofs[i]:ofs[i+1]]>0
        rew=tok.decode(po.tolist(),errors='replace')
        assert bool(hits.all())==(rew==t)
        rec=dict(n=1,targets=len(loc),right=int(hits[valid].sum()),exact=int(hits.all()),detect=int(changed[valid].sum()),wrong_edit=int(changed[~valid].sum()),others=int((~valid).sum()),outside_errors=int((~hits[~valid]).sum()))
        if i%2:
            ok=hits[valid].all()and rows[-1][3]
            rec.update(pairs=1,both=int(ok),both_exact=int(hits.all()and rows[-1][4]))
        if 640<=i<880 and 'swap' in z:
            where=loc[0];b=ofs[i]+where-ofs[640];want=ref[i^1][where]
            assert want!=ref[i][where]
            for name in ('swap','swap_kp','swap_kc'):
                rec[name]=int(z[name][b]==want)
                rec[name+'_normal']=int(z[name][b]==ref[i][where])
                rec[name+'_moved']=int(z[name][b]!=po[where])
                rec[name+'_from_correct']=int(hits[where]and z[name][b]==want)
        groups[g].update(rec);groups[g+'_'+word].update(rec)
        rows.append([arm,i,g,int(hits[valid].all()),int(hits.all()),s,t,rew])
    return groups,rows

extra=np.load(d(832)/'readout.npz')
scores={};raw=[]
for arm in ['lexical','matched','margin','scrambled','logit','semantic','frozen','output','base']:
    guard()
    if arm in ['lexical','matched','margin','scrambled']:
        z=dict(np.load(d(830)/(arm+'_320.npz')))
    else:
        z=dict(packet=extra['base'],pred=extra[arm],gate=extra[arm+'_mask']if arm!='base'else extra['base']*0)
    scores[arm],rws=score_word(z,arm)
    raw.extend(rws)
    if False:print(arm,[(v['right'],v['both'],v['exact'],v['wrong_edit'],v['outside_errors'])for k,v in scores[arm].items()if '_'not in k])
w.check(True)
challenge=read(a(833)/'score.json')
input2=read(a(833)/'inputs.json')
assert sha(a(833)/'score.json')=='710dead40a51d375994e81a085b939aeaaf558dc8dbeccd1cc1ffdc3c136544e'
u=np.load(d(834)/'features.npz')
off=u['offsets'];assert np.array_equal(off,np.cumsum([0]+list(map(len,input2))))
def check2(output,gate):
    sc=collections.defaultdict(collections.Counter);lines=[]
    for i,(g,s,v,t,j,answer,tag) in enumerate(challenge):
        assert tok.decode(input2[i])==s
        x=output[off[i]:off[i+1]]
        diff=tok.decode(x.tolist())
        key=tok.decode([int(x[j])]).strip()
        assert tok.decode([answer]).strip()==t
        hit=int(x[j]==answer);valid=int(gate[off[i]+j])
        y=input2[i].copy();y[j]=answer
        info=dict(total=1,right=hit,edit=valid,exact=int(np.array_equal(x,y)),else_err=int((x!=y).sum())-1+hit)
        if i<192:
            if i%2==1:info['both']=int(hit and lines[-1][4])
            if i%4>=2:info['flip']=int(key!=lines[-2][3])
            if i%4==3:info['four']=int(hit and all(z[4]for z in lines[-3:]))
        for k in (g,g+'_'+v,v,'verbs' if i<192 else 'keep'):
            sc[k].update(info)
        lines.append([s,v,t,key,hit,diff])
    return sc,lines
control,examples=check2(u['outids'],u['ok'])

current=dict(np.load(d(837)/'margin_320.npz'))
now,after=check2(current['challenge_pred'],current['challenge_ok'])
for i in read(a(835)/'replace.json'):
    new=read(a(835)/'inputs.json')[read(a(835)/'replace.json').index(i)]
    assert all(extra['base'][ofs[i]:ofs[i+1]]==ids[i])
    ids[i]=new;ref[i]=new.copy();l=gold[i][4][0];ref[i][l]=read(a(828)/'training.json')['train'][i][1]
    gold[i][1:3]=[tok.decode(ids[i]),tok.decode(ref[i])]
scores['balanced_raw'],rnew=score_word(current,'balanced_raw')
raw.extend(rnew)
# All training edits allowed: keep raw trained branch decisions and D outputs.
# V832 baseline D only aligns with unmodified V828 rows outside the new training split.
keep=(current['gate']>0)&current['allow']
assert np.all(current['allow'][:ofs[640]][current['gate'][:ofs[640]]>0])
scores['balanced'],rnew=score_word(dict(packet=current['packet'],gate=keep,pred=np.where((np.arange(len(keep))<ofs[640])|keep,current['pred'],extra['base'])),'balanced')
raw.extend(rnew)

import itertools
A=a(817)
g=read(A/'gold.json');select=read(A/'select.json');inputs=read(A/'inputs.json');train=read(A/'train.json')
classes=g['classes'];rows=g['rows']
seen=set();hits=[];labels=[];tags=[];modal=collections.defaultdict(collections.Counter);allc=collections.Counter()
for i,r in enumerate(rows):
    assert r['ids']==inputs[i]
    for u,v,s,l,y in r['hits']:
        key=tuple(r['ids'][u:v+1])
        if i<2436:
            seen.add(l)
            tags.append([i,v,classes.index(y)])
            modal[key][classes.index(y)]+=1;allc[classes.index(y)]+=1
        else:
            j=select[len(hits)]
            assert [j[0],j[1]]==[i,v] and inputs[j[2]]==list(key) and j[3]==v-u
            hits.append((i,r['doc'],s,l,key,y,r['split']))
            labels.append(classes.index(y)if y in classes else -1)
assert train==tags and len(hits)==1294
Y=np.array(labels);idx=np.arange(len(hits));dev=idx[:1118];new=idx[1118:1166];old=idx[1166:]
unseen=[i for i in dev if hits[i][3]not in seen]
base=np.array([(modal[h[4]]or allc).most_common(1)[0][0]for h in hits])
def groups(xs,key):
    d=collections.defaultdict(list)
    for i in xs:d[key(hits[i])].append(int(i))
    return d
pairs=[]
for k,xs in groups(dev,lambda h:(h[4],h[5][0])).items():
    candidates=[(i,j) for i,j in itertools.combinations(xs,2)if Y[i]!=Y[j]and hits[i][1]!=hits[j][1]]
    if candidates:pairs.append(candidates[0])
def n(z):return int(np.sum(z))
def diag(t,pairs):
    # two senses used by scorer only
    def diff(i,j):return t[i,Y[i]]+t[j,Y[j]]-t[i,Y[j]]-t[j,Y[i]]
    return [sum(int(c(diff(i,j)))for i,j in pairs) for c in (lambda x:x>1e-5,lambda x:x< -1e-5,lambda x:abs(x)<=1e-5)]
X=Path('research/artifacts/ed_v823_dec16')
assert sha(X/'labels.json')=='9b4d7ae7205892777775a69c2350eaf4f42225a7fd2c101511abe375bd0359e4'
xx=read(X/'inputs.json');lab=read(X/'labels.json')
assert len(xx)==len(lab)==128
for i in range(0,len(xx),2):
    assert sorted(xx[i])==sorted(xx[i+1])and lab[i][-1]==list(reversed(lab[i+1][-1]))
f=Path('runs/ed_v824_dec16/features.npz')
assert sha(f)==read(f.parent/'result.json')['exports'][f.name]
test=np.load(f)
locs=np.array([v[5] for v in lab])+test['offsets'][:-1,None]
targets=np.array([[classes.index(c)for c in v[6]]for v in lab])
def comp(scores,keep):
    y=targets[keep]
    z=scores[keep]
    preds=z.argmax(-1)
    correct=preds==y
    diff=np.take_along_axis(z,y[:,:,None],-1).squeeze(-1)-np.take_along_axis(z,y[:,::-1,None],-1).squeeze(-1)
    return dict(n=len(y),token=n(correct),both=n(correct.all(1)),order_robust=n(correct.reshape(-1,4).all(1)),changes=n(preds[:,0]!=preds[:,1]),margin=n(diff.sum(1)>1e-5),tie=n(np.abs(diff.sum(1))<=1e-5),margin_both=n((diff.sum(1)>1e-5).reshape(-1,2).all(1)))

natural={}
for arm in ['lexical','matched','margin','scrambled','balanced']:
  z=current if arm=='balanced'else np.load(d(830)/(arm+'_320.npz'))
  mat=z['web'];pred=mat.argmax(-1)
  c=pred==Y[dev]
  natural[arm]=dict(total=len(c),correct=n(c),unseen=[n(c[unseen]),len(unseen)],pairs=[sum(int(c[i]and c[j])for i,j in pairs),len(pairs)],change=sum(int(pred[i]!=pred[j])for i,j in pairs),rank=diag(mat,pairs),old=comp(z['joint'][locs],np.ones(len(targets),bool)))

def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
u=np.load(d(834)/'features.npz')
def factor(x):
    # rows per tetrad = indefinite1,indefinite2,definite1,definite2
    z=norm(x.astype(float)).reshape(-1,4,x.shape[1])
    a,b,c,d=z.transpose(1,0,2)
    L2=lambda w:np.sum(w*w,-1)
    ar=L2(a+b-c-d)/16
    ob=L2(a+c-b-d)/16
    inter=L2(a+d-c-b)/16
    return dict(article=float(ar.mean()),object=float(ob.mean()),interaction=float(inter.mean()),obj_larger=int(np.sum(ob>ar)))
where=off[:192]+[r[4]for r in challenge[:192]]
factorial={}
for arm,packet in [('margin',u['act']),('balanced',current['challenge_act'])]:
    stream=packet[where]
    positional=where+2
    stages=dict(h=u['h'][where],h_obj=u['h'][positional],base=u['packet'][where],kp=stream[:,:128],kc=stream[:,128:],joint=norm(stream[:,128:]+stream[:,:128]))
    factorial[arm]={}
    for i,v in enumerate(['hold','raise','save','drop']):
        cur=slice(48*i,48*i+48)
        factorial[arm][v]={k:factor(t[cur]) for k,t in stages.items()}

# Offline only. Learn one direction on authored training positions. Reading classes held fixed.
def signed(v):
    return (v>1.e-7).astype(int)
def embed(z):
    return dict(kp=z[:,:128],kc=z[:,128:],joint=norm(z[:,:128]+z[:,128:]))
def test_direction(x,train):
    z=norm(x.astype(float)).reshape(12,2,2,-1)
    tg=norm(train.astype(float)).reshape(-1,2,train.shape[1])
    diff=tg[:,0]-tg[:,1]
    mid=tg.mean(axis=(0,1))
    normal=norm(diff.mean(0))
    pred=(z-mid)@normal
    out={}
    for sl,name in [(slice(0,4),'familiar'),(slice(4,8),'observed'),(slice(8,12),'fresh'),(slice(4,12),'outside'),(slice(0,12),'all')]:
        e=pred[sl]
        gaps=e[:,:,0]-e[:,:,1]
        correct=(e*np.array([1.,-1.])>1e-7)
        outside=(e[:,:,0]-e[:,:,1]).mean(1)
        out[name]=dict(correct=int(correct.sum()),directed=int(signed(gaps).sum()),pairs=int((gaps>1e-7).all(1).sum()),four=int(correct.all((1,2)).sum()),mean=float(outside.mean()))
        if name in ['all','outside']:
            flips=np.array(list(itertools.product([1,-1],repeat=len(e))))
            out[name]['p']=float(np.mean(flips@outside>=outside.sum()-1e-10))
    return out
prez=np.load(d(830)/'margin_320.npz');orig=np.load(d(829)/'features.npz')
assert [gold[i][3]for i in range(64,128)]==['hold']*64
def asrho(data,ix):
    r=np.zeros((len(ix),1024),np.float32)
    r[np.arange(len(ix))[:,None],data['ix'][ix]]=data['wt'][ix]
    return r
directions={}
for arm,edata,tdata in [('margin',u['act'],prez),('balanced',current['challenge_act'],current)]:
    tt=ofs[64:128]+np.array([gold[i][4][0]for i in range(64,128)])
    ev=where[:48]
    stages=embed(edata[ev])
    tr=embed(tdata['packet'][tt])
    if arm=='margin':
        stages.update(frozen=u['packet'][ev],h=u['h'][ev],rho=asrho(u,ev))
        tr.update(frozen=orig['packet'][tt],h=orig['h'][tt],rho=asrho(orig,tt))
    directions[arm]={k:test_direction(x,tr[k])for k,x in stages.items()}

# Complement span used at score time only. No access to any held-out reference during learning.
def obj(x,orig,start,stop):
    return norm(np.stack([norm(x[l:r].astype(float)).mean(0)for l,r in zip(start,stop)]))
def calib(t):
    if isinstance(t,np.generic):return t.item()
    raise TypeError(type(t))
complement={}
for arm,edata,tdata in [('margin',u['act'],prez),('balanced',current['challenge_act'],current)]:
    tt=ofs[64:128]+np.array([gold[i][4][0]for i in range(64,128)])
    ev=where[:48]
    assert all(tok.decode(input2[j][challenge[j][4]+2:-1]).strip()==challenge[j][-1][-1] for j in range(48))
    e=obj(edata,u,ev+2,off[1:49]-1);t=obj(tdata['packet'],orig,tt+2,ofs[65:129]-1)
    es,ts=embed(e),embed(t)
    if arm=='margin':
        for key in ['h','packet']:
            es[key]=obj(u[key],u,ev+2,off[1:49]-1)
            ts[key]=obj(orig[key],orig,tt+2,ofs[65:129]-1)
    complement[arm]={k:test_direction(x,ts[k])for k,x in es.items()}
    print(arm,[(k,s['outside']['correct'],s['outside']['directed'],s['outside']['mean'],s['outside']['p'])for k,s in complement[arm].items()])

# Probe anchored categories for hold with existing memberships. V834's saved ix/wt are
# V784's, so only score V830 and V837 on their own logged memberships for V828.
def top_routes(data):
    target=np.array([ofs[i]+gold[i][4][0]for i in range(1040)])
    def which(g):return [i for i,(k,_,_,v,*_)in enumerate(gold)if k==g and v=='hold']
    q=asrho(data,target)
    ts=which('train')
    prob=q[ts].reshape(-1,2,1024).mean(0)
    delta=prob[0]-prob[1]
    out=[]
    for sign in [1,-1]:
        for slot in np.argsort(-sign*delta)[:4]:
            by={g:q[which(g),slot].reshape(-1,2).mean(0).tolist()for g in ['train','surface','cue','both']}
            out.append(dict(slot=int(slot),means=by))
    pred={}
    for k in ['train','surface','cue','both']:
        rx=q[which(k)].reshape(-1,2,1024)
        gap=(rx[:,0]-rx[:,1])@delta
        pred[k]=[int(sum(gap>1e-7)),int(sum(abs(gap)<=1e-7)),len(gap)]
    return dict(anchors=out,paired=pred)
route={name:top_routes(t)for name,t in [('margin',prez),('balanced',current)]}
print('route',[(k,v['paired'],v['anchors'][0],v['anchors'][4])for k,v in route.items()])
guard()
out=Path('../outputs/FDT_LEXICAL_TRANSFER_20261216_evidence')
def summarize(x):
    subset=x[:48]
    return dict(counts=dict(collections.Counter(t[3] for t in subset)),correct=sum(t[4]for t in subset),flips=sum(int(t[3]!=subset[i-2][3])for i,t in enumerate(subset)if i%4>=2))
physical={}
for k in (829,830,832,834,836,837):
    rec=read(d(k)/'result.json')
    physical[str(k)]={key:rec[key] for key in ('plan_SHA','updates','calls','seconds','exports')}
    if k in [830,837]:
        physical[str(k)]['arms']=rec['arms']
        assert rec['base_updates']==0
result=dict(arms=scores,web=natural,challenge=dict(margin=control,balanced=now),hold=dict(margin=summarize(examples),balanced=summarize(after)),factorial=factorial,directions=directions,complement=complement,routes=route,runs=physical)
assert len(raw)==1040*11 and len(after)==len(examples)==212
print(result['hold'])
if 'write' in __import__('sys').argv:
    out.mkdir()
    for p,x in [('metrics',result),('substitutions',raw),('article',dict(margin=examples,balanced=after))]:
        dest=out/(p+'.json')
        with dest.open('x')as fp:json.dump(x,fp,default=calib,sort_keys=True,allow_nan=False,indent=1)
        print(p,sha(dest))
