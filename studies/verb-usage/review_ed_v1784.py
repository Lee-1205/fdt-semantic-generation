"""Independent evaluation using stored outputs only."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1637 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<45 and shutil.disk_usage('.').free>82*2**30+513*2**20
A=Path('research/artifacts')
E=Path('../outputs/FDT_VERB_USAGE_20261221_evidence/')
def art(i):return A/('ed_v%s_dec17'%i)
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(f.read_text('utf-8-sig'))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
extra={}
def path(i,n):
    p=art(i)/n
    if p not in extra:extra[p]=sha(p)
    return p
def ar(i,n):return dict(np.load(path(i,n+'.npz'),allow_pickle=False))
def ob(i,n):return read(path(i,n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    guard()
    assert sum(p.stat().st_size for p in E.iterdir())+len(b.encode('utf8')) < 2**20
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)

def audit():
    jobs=[1752,1753,1754,1755,1757,1758,1759,1761,1762,1764,1765,1767,1768,1769,1770,1771,1772,1773,1775,1776,1777,1778,1780,1781,1782]
    failed=[]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in [1752,1753,1754,1755,1757,1758,1759,1761,1762,1764,1765,1767,1768,1769,1770,1771,1772,1773,1775,1776,1777,1778,1780,1781,1782]:
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in [1769,1772]:assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
        for k,v in plan['files'].items():
            if k not in hashes:hashes[k]=sha(k)
            assert hashes[k]==v
        if i in failed:assert f['status']=='STOPPED'
        else:
            h=f['report'];assert f['status']=='CPU_PREFLIGHT_PASS'and h['plan_SHA']==sha(art(i)/'proposal.json')
            assert h['calls']<=plan['max_calls'] and h['updates']==0 and not h['CUDA_initialized']
            reports.append(h)
        memory.append(f['memory'])
        size=sum(p.stat().st_size for p in art(i).rglob('*')if p.is_file());total+=size
        rows[i]=dict(status=f['status'],size=size,gone=ex['all_owned_processes_gone'],
            files={p.name:sha(p)for p in art(i).iterdir() if p.is_file()},report=f['report'])
    return dict(completed=len(reports),stops=failed,all_gone=True,bytes=total,
        min_available=min(x['min_ram']for x in memory),min_commit=min(x['min_commit']for x in memory),
        max_system_load=max(x['max_load']for x in memory),successful_min_drive=min(h['min_free']for h in reports),
        successful_peak_private=max(h['peak']for h in reports),steps=sum(h['calls'] for h in reports),
        seconds=sum(h['seconds']for h in reports),linear_solves=sum(h['solves'] for h in reports),neural_updates=0),rows,hashes


def inputs():
    q=ar('946c','choice');b=ar(1355,'boundaries');o=b['o'];a=ar(1758,'scoring')
    lab={o[i]+k:h for i,(_,row,_,_)in enumerate(ob(900,'scoring')['test'])for k,h in row}
    assert set(lab)==set(q['test'])and len(lab)==28375
    sel=np.array([lab[t]>=26 for t in q['test']])
    p=q['test'][sel];G=q['gold'][sel]
    assert len(G)==15415 and (G>=0).sum()==15266
    d=b['doc'][np.searchsorted(o,p,side='right')-1]
    assert len(set(d))==66 and not set(d)&set(ar(1354,'boundaries')['doc'])
    pos=ar(1759,'result')['pos'];index=np.full(o[-1],-1);index[pos]=np.arange(len(pos));i=index[p];seen=i>=0
    data=ar(1759,'result')
    x=np.where(seen,data['group'][i],-1)
    assert np.array_equal(d[seen],data['doc'][i[seen]])
    w=ar(1100,'dev_audit')['surface'][p]
    m=ar(1100,'dev')['mark'][p];g=ar(1758,'bank')['o']
    assert np.array_equal(ar(1100,'dev_audit')['family'][p][seen],a['f'][g[x[seen]]])
    inv={ (int(k),int(t)):j for j,(k,t)in enumerate(zip(np.repeat(np.arange(len(g)-1),np.diff(g)),a['h'])) }
    assert len(inv)==len(a['h'])
    gold=np.array([inv.get((r,h),-1)for r,h in zip(x,G)])
    return p,d,w,m,x,g,gold,i,G
def analysis(methods,values,main,refs):
    p,d,w,m,x,g,goal,i,G=inputs()
    seen=i>=0
    pred=values[i].copy();pred[~seen]=-1
    assert pred.shape==(len(p),len(methods))
    assert (pred[seen]>=g[x[seen],None]).all() and (pred[seen]<g[x[seen]+1,None]).all()
    ok=(pred==goal[:,None])&(goal>=0)[:,None]
    multi=seen&(np.diff(g)[x]>1)
    possible=goal>=0
    k=methods.index(main);base=methods.index('common')
    def compare(rows):
        u,l,c=np.unique(d[rows],return_inverse=True,return_counts=True)
        h=np.zeros((len(u),len(methods)),int);np.add.at(h,l.ravel(),ok[rows])
        q=np.random.default_rng(1756).integers(len(u),size=(3000,len(u)))
        ci={}
        for name in refs:
            b=methods.index(name)
            r=(h[:,k]-h[:,b])[q].sum(1)/c[q].sum(1)
            ci[name]=np.quantile(r,[.025,.975])
        return dict(size=int(rows.sum()),hits=ok[rows].sum(0),lower_upper=ci,ceiling=int((rows&possible).sum()))
    pairs=defaultdict(list)
    for j in np.flatnonzero(possible&multi):pairs[x[j],w[j],m[j]].append(j)
    both=[];flip=[];a=[];b=[]
    for group,loc in pairs.items():
        t,u=np.triu_indices(len(loc),1)
        l=np.asarray(loc)[t];r=np.asarray(loc)[u]
        keep=(d[l]!=d[r])&(goal[l]!=goal[r])
        if not keep.any():continue
        L=l[keep];R=r[keep]
        both.append((ok[L]&ok[R]).mean(0));flip.append((pred[L]!=pred[R]).mean(0))
        a.extend(L);b.extend(R)
    assert not np.array(both)[:,base].any()
    diffs=ok[:,k].astype(int)-ok[:,base]
    unique,s=np.unique(x[possible],return_inverse=True)
    advance=np.bincount(s.ravel(),weights=diffs[possible])
    matched=dict(groups=len(both),comparisons=len(a),positions=len(set(a+b)),both=np.mean(both,0),change=np.mean(flip,0),
        raw_both=(ok[a]&ok[b]).sum(0))
    return dict(methods=methods,primary=main,all=compare(p>=0),seen=compare(seen),possible=compare(possible),
        competing=compare(possible&multi),rare=compare(possible&~ok[:,base]),frequent=compare(ok[:,base]),matched=matched,
        gain=int((diffs>0).sum()),drop=int((diffs<0).sum()),improved_roots=int((advance>0).sum()),declined_roots=int((advance<0).sum()),roots=len(unique))
cpu,rows,files=audit()
a=ar(1778,'results');b=ar(1782,'results');G=ar(1780,'permutation')['ids']
assert np.all(G!=np.arange(len(G))) and len(np.unique(G))==14097
for key in ['pos','group']:assert np.array_equal(a[key],b[key])
assert np.array_equal(a['pred'][:,:2],b['pred'][:,:2])
m=ob(1778,'protocol')['methods'][:8]+['null_'+s for s in ob(1782,'protocol')['methods'][2:12]]+['common']
v=np.column_stack([a['pred'][:,:8],b['pred'][:,2:12],ar(1759,'result')['pred'][:,0]])
p,d,s,tag,x,g,y,i,G=inputs()
# Target-blind check for any repeat of a neighbouring word under an identical predicate.
seen=i>=0
near=ar(1775,'dev')['idx']
bucket=defaultdict(set)
keys=ar(1758,'scoring')
owners={key:n for n,key in enumerate(keys['f'][g[:-1]])}
train=ar(1752,'scoring')['f'];guide=ar(1752,'answers')['goal']
for pos,(u,vv)in enumerate([(train[guide],ar(1775,'fit')['idx']),(ar(1757,'gloss')['f'],ar(1775,'gloss')['idx'])]):
    for j,(root,words)in enumerate(zip(u,vv)):
        if j%8192==0:guard()
        bucket[owners[root]].update(int(k) for k in words if k>=0)
hit=np.array([bool(r>=0 and bucket[r].intersection(near[t]))for r,t in zip(x,i)])
pred=v[i];ok=(pred==y[:,None])&(y>=0)[:,None]
detail={}
for k,mask in [('repeat',hit),('disjoint',~hit),('novel_multi',~hit&(np.diff(g)[x]>1))]:
    rowsel=mask&(y>=0)
    detail[k]=dict(n=rowsel.sum(),hits=ok[rowsel].sum(0))

disjoint=(y>=0)&~hit&(np.diff(g)[x]>1)
active=(near[i]>=0).any(1)
contrast={}
def paired(mask,axis):
    matched=np.flatnonzero(mask)
    group,back,count=np.unique(axis[mask],return_inverse=True,return_counts=True)
    compare=[10,0,18]
    change=ok[mask][:,[4]].astype(int)-ok[mask][:,compare]
    a=np.zeros((len(group),3),int);np.add.at(a,back.reshape(-1),change)
    rng=np.random.default_rng(1784);fraction=[]
    for _ in range(30):
        guard()
        q=rng.integers(0,len(a),size=(100,len(a)))
        fraction.append(a[q].sum(1)/count[q].sum(1)[:,None])
    return dict(groups=len(group),comparators=compare,wins=(a>0).sum(0),drops=(a<0).sum(0),
        net=a.sum(0),max_gain=a.max(0),top5=np.sort(a,axis=0)[-5:].sum(0),
        ci=np.quantile(np.vstack(fraction),[.025,.975],axis=0))
for name,mask in [('complete',y>=0),('disjoint_poly',disjoint),('nonempty_poly',disjoint&active),
                  ('common_window',hit&(y>=0)&(np.diff(g)[x]>1))]:
    contrast[name]=dict(size=mask.sum(),hits=ok[mask].sum(0),roots=paired(mask,x),docs=paired(mask,d))
print(contrast['disjoint_poly'],contrast['nonempty_poly']['size'],contrast['complete']['roots'])
print('unknown',sum((s==1)&(y>=0)))
initial=read(E/'initial.json')
assert np.array_equal(read(E/'identity.json')['stats']['all']['hits'],ok.sum(0))

all_sets=ob(942,'translation');lex=ob(1096,'roots');S=defaultdict(set)
for key,val in all_sets.items():
    if len(val)==1 and '%2:'in key:S[key.split('%')[0]].add(val[0])
mapping=ar(1767,'mapping');output=ob(1769,'forms')
alt=mapping['alt'];have=alt>=0
assert mapping['valid'].all()
for t,(src,meaning,dst,actual)in enumerate(zip(keys['f'],keys['h'],alt,output)):
    assert meaning in S[lex[src]]
    if dst>=0:assert src!=dst and meaning in S[lex[dst]] and actual==lex[dst]
    else:assert actual==''
alt_stats={}
for col in [0,4,6,10,18]:
    ready=seen&have[pred[:,col]]
    alt_stats[m[col]]=dict(all=int(ready.sum()),linked=int((ready&ok[:,col]).sum()),
        correct=ok[:,col].sum(),possible=((y>=0)&have[y]).sum())
print(alt_stats)
choices=ob(1733,'alternatives');labels=ob(1733,'labels')
goal=np.array([choices[j//2][u['choice']]for j,u in enumerate(labels)])
events=ar(1735,'packet')
idx=ar(1768,'decisions')['pred'];methods=ob(1768,'protocol')['names']
links=ar(1770,'links');scores=ar(1770,'selected')
Z=ar(1528,'vectors')['residual'];verbs=links['src']
assert np.array_equal(Z[verbs],events['roles'][:,5])
assert np.array_equal(Z[links['obj']],events['roles'][:,6])
assert np.array_equal(verbs[:,None],keys['f'][idx][:,:1]) and np.all(verbs[:,None]==keys['f'][idx])
frames=np.arange(320);peer=frames^1
assert np.array_equal(idx[:,5],idx[peer,1])
assert np.array_equal(idx[:,6],idx[peer,3])
assert np.array_equal(links['entry'][links['begin']+np.array([a.argmax()for a in np.split(links['mass'],links['begin'][1:])])],idx[:,1])
possible=np.array([S[g]&S[lex[t]] for g,t in zip(goal,verbs)],dtype=object)
covered=np.array([bool(s)for s in possible])
fitted=np.array([bool(s.intersection(keys['h'][keys['f']==t]))for s,t in zip(possible,verbs)])
eligible=np.array([v in {lex[j] for j in labels0}for v,labels0 in zip(goal,np.split(links['labels'],links['ptr'][1:-1]))])
assert (covered==eligible).all()
assert not set(keys['f'][idx[:,0]]).difference(verbs)
out=ob(1769,'generated');contextual=ob(1772,'generated')
def summarize(data,plan):
    stats={}
    for key,block in data.items():
        pred=plan[key]
        t=block['sent'];b=block['base']
        assert all(lex[ii]==a if ii>=0 else not a for ii,a in zip(pred,b))
        assert np.all(pred!=verbs)
        right=np.array([u==g['target']for u,g in zip(t,labels)])
        target=goal==b
        assert np.all(~right|target)
        # The receiver must retain all non-verb slots when a replacement is emitted.
        for row,sent in enumerate(t):
            if sent is None:continue
            inp=labels[row]['original'].split();ans=sent.split()
            dif=[i for i,(a,z)in enumerate(zip(ans,inp)) if a!=z]
            assert len(ans)==len(inp) and len(dif)<=1
        stats[key]=dict(selected=target.sum(),exact=right.sum(),both=right.reshape(-1,2).all(1).sum(),silent=t.count(None),
            missing=(pred<0).sum(),unique=len(set(b)-{'',None}),voices=right.reshape(-1,4,2).sum((0,2)))
    return stats
first=summarize(out,{**{name:alt[z]for name,z in zip(methods,idx.T)},'zero':np.full(320,-1)})
second=summarize(contextual,scores)
for key in ['regular','mid']:
    donor='swap' if key=='regular'else 'mid_swap'
    assert list(np.array(out[key]['base'])[peer])==out[donor]['base']
    first[key]['equivalent_sense']=sum(h in ref for ref,h in zip(possible,keys['h'][idx[:,methods.index(key)]]))
    first[key]['switched']=sum(bool(a and b and a!=b)for a,b in zip(out[key]['base'],out[donor]['base']))
print('ceiling',covered.sum(),fitted.sum())
print(first['regular'],second)
examples=[dict(sentence=z['original'],designated=z['target'],single=out['regular']['sent'][k],peer=out['swap']['sent'][k],
    membership=contextual['membership']['sent'][k],joint=contextual['joint']['sent'][k],light=contextual['light']['sent'][k])
    for k,z in enumerate(labels)]
protocols={str(k):ob(k,f)for k,f in [(1752,'protocol'),(1754,'inventory'),(1757,'contract'),(1758,'protocol'),(1762,'protocol'),(1767,'counts'),(1768,'protocol'),(1770,'methods')]}
cpu['adaptive_range']=[fun(ob(i,'cpu_preflight_owned/final_status')['memory']['adaptive_private_bytes']for i in rows)for fun in (min,max)]
print(cpu)
pre=E;E=E/'finish';E.mkdir()
write('details',examples)
write('interpretation',dict(protocols=protocols,eligible=eligible.sum(),trained=fitted.sum(),realized=alt_stats,
    contrast=contrast,columns=m,first=first,second=second))
write('trace',dict(rows=rows,inputs=files,extra={str(k):v for k,v in extra.items()}))
write('complete',dict(cpu=cpu,script=sha(__file__),files={str(f.relative_to(pre)):sha(f)for f in list(pre.glob('*.json'))+list(E.glob('*.json'))}))
