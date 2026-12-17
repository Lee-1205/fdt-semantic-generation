"""V1149. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_ENGLISH_BINDING_20261217_evidence')
import numpy as np

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))
os.environ['OMP_NUM_THREADS']='1'
d=Path('runs/ed_v1146_dec17')
p=read(d/'plan.json');r=read(d/'result.json');f=read(d/'final_status.json')
n=read(d/'root_terminal_native.json');pre=read(art(1146)/'cpu_preflight_owned/final_status.json')
assert sha(d/'plan.json')==n['sha']==r['plan_SHA']=='ecbd72f1144e8303a93c19b4e27845328a4038b2a6213ba890954aea80e06cbf'
assert n['ownerExit']==f['exit_code']==0 and f['exit']['all_owned_processes_gone']and f['status']=='COMPLETE'
assert f['launches']==1 and len(n['seen'])==4 and not n['remaining']
w=read(d/'worker_started.json');ids=[n['ownerProxy'],f['owner_pid'],f['worker_proxy_pid'],w['pid']]
for t,pid in enumerate(ids):
    z=n['seen'][str(pid)]
    assert z['CreationDate'] and z['ExecutablePath'] and ('supervise'if t<2 else 'run')+'_ed_v1146_gpu.py' in z['CommandLine']
    if t:assert z['ParentProcessId']==ids[t-1]
assert n['records'] and read(d/'latest.json')['updates']==3864 and read(d/'progress.json')['phase']=='terminal'
assert r['rows']==246744 and r['updates']==3864 and r['base_updates']==0 and sum(r['calls'].values())==4320
assert r['seeds'][0]==r['seeds'][1]
assert p['proposal']==sha(art(1146)/'proposal.json') and p['checked']==sha(art(1146)/'checked.json')
assert pre['exit']['all_owned_processes_gone']and pre['actual']['identity_verified'] and pre['report']['temporary_steps']==6 and pre['report']['calls']['probe']==14
for path,h in p['files'].items():
    guard();assert sha(path)==h
for k,h in r['exports'].items():
    guard();assert sha(d/k)==h
audit={}
for i in (1144,1145,1147,1148):
    path=art(i)/'cpu_preflight_owned/final_status.json';a=read(path)
    assert a['launches']==1 and a['exit']['all_owned_processes_gone']
    assert a['worker_exit_code']==int(i==1147)
    assert a['actual']['identity_verified']
    if i!=1147:assert a['report']['plan_SHA']==sha(art(i)/'proposal.json')
    for file,h in ob(i,'proposal')['files'].items():guard();assert sha(file)==h
    audit[i]=dict(hash=sha(path),exit=a['worker_exit_code'],files={f.name:sha(f) for f in art(i).iterdir()if f.is_file()})
audit[1146]=dict(files={f.name:sha(f)for f in d.iterdir()if f.is_file()},pids=ids)
import torch
torch.set_num_threads(2)
guard()
O=ar(1144,'order')['order'];P=ar(1145,'fit')['o'];Target=ar(1144,'train')['target']
assert np.all(np.sort(O,axis=1)==np.arange(10281))
assert np.all(Target[:,2]>=-1) and np.all(Target[:,2]<np.repeat(np.diff(P),np.diff(P)))
counts=np.column_stack([np.diff(P),np.add.reduceat((Target[:,0]>=0).astype(int),P[:-1]),np.ones(len(P)-1,int)])
expected=np.concatenate([np.add.reduceat(counts[row],np.arange(0,len(row),64),axis=0)for row in O])
trajectory={};raw={}
for arm in p['variants']:
    y0=None
    for step in p['keep']:
        guard()
        z=torch.load(d/(arm+'_'+str(step)+'.pt'),map_location='cpu',weights_only=True)
        assert z['arm']==arm and z['frozen']==r['frozen'] and z['plan']==n['sha']and z['epoch']==step//161
        assert z['attempt']==z['successful']==z['cursor']==z['step']==len(z['history'])==step
        assert z['completed']==z['calls']['train']==step+1932*int(arm=='tree')
        assert np.array_equal(z['order'].numpy(),O) and z['scaler'] is None and z['accum']==0
        assert z['gpu'].numel()>0 and z['cpu'].numel()>0 and z['python'] and z['numpy']
        assert all(torch.isfinite(t).all() for t in z['model'].values())
        assert set(z['ownership'][0])==set(z['model'])
        m=z['optimizer']['state']
        assert m and all(int(a['step'])==step and torch.isfinite(a['exp_avg']).all() and torch.isfinite(a['exp_avg_sq']).all() for a in m.values())
        hist=np.asarray(z['history'])
        assert np.array_equal(hist[:,[2,4,3]],expected[:step])and np.isfinite(hist).all() and hist[:,1].min()>0
        if y0 is not None:assert np.array_equal(hist[:len(y0)],y0)
        y0=hist
    assert np.allclose(hist.reshape(12,161,12).sum(1),r['arms'][arm]['history'])
    trajectory[arm]=dict(n=sum(q.numel()for q in z['model'].values()),adam=len(m),epochs=hist.reshape(12,161,12).mean(1)[:,[0,1,6,7,8,9,10,11]].tolist())
    raw[arm]=dict(np.load(d/(arm+'.npz'),allow_pickle=False))
guard()
def examine(name,a,t,o):
    arm,mode=t.split('_');key=name+'_'+mode+'_'
    logits,I,S=[raw[arm][key+k]for k in ['logit','indices','scores']]
    assert np.isfinite(logits).all()and np.isfinite(S).all()
    # independently enumerate all 4 combinations and check optimum
    seen=[];sidx=np.repeat(np.arange(len(o)-1),np.diff(o))
    for u in np.where(1/(1+np.exp(-logits.astype(float)))>=.75)[0]:
        row=int(sidx[u]);off=o[row]
        if o[row+1]-off<3:continue
        cand={ (int(l)+off,int(r)+off):float(S[u,0,b])+float(S[u,1,c])for b,l in enumerate(I[u,0])for c,r in enumerate(I[u,1])if l!=r}
        v=a[len(seen)]
        assert v[0]==row and v[2]==u and cand[v[1],v[3]]>=max(cand.values())-1.e-6
        assert off<=min(v[1:])and max(v[1:])<o[row+1]and len(set(v[1:]))==3
        seen.append(u)
    assert len(seen)==len(a)
def ci(diff,docs):
    ids=np.unique(docs,return_inverse=True)[1].reshape(-1);n=ids.max()+1
    g=np.random.default_rng(1149)
    draws=g.integers(n,size=(3000,n))
    scores=np.bincount(ids,weights=diff)[draws].sum(1)/np.bincount(ids)[draws].sum(1)
    return dict(gain=int((diff>0).sum()),loss=int((diff<0).sum()),percentile=(100*np.quantile(scores,[.025,.975])).tolist())
results={};examples={};joint={};union=[]
for name in ('dev','transfer','swap'):
    guard();data=ar(1148,name);y=ob(1148,name)
    assert y['previous']==ob(1142,name)['normal']
    if name=='swap':
        s=ar(1132,'score_only');order=s['order'].argsort().reshape(-1,2);q=ar(1133,'index')
        words=ob(1132,'words');o=q['o']
        h=np.array([[r]+(row[2:]+o[r]).tolist() for row,u in zip(s['record'],order,strict=True)for r in u])
        old=q['ix']
    else:
        h=ar(1124,name)['h'];old=ar(1129,name+'_role')['combined']
        words=ob(1093,'dev_words')if name=='dev'else ob(1121,'words')
        o=ar(1145,name)['o']
    W=np.array([u.lower()for sent in words for u in sent]);Y=W[h[:,1:]]
    far=abs(h[:,[1,3]]-h[:,2:3]).max(1)>3
    long=np.diff(o)[h[:,0]]>32
    scores={};direct={};xt={}
    if name!='swap':
        mult=np.bincount(h[:,0])[h[:,0]]>1
        doc=np.asarray(ob(1093,'dev_docs') if name=='dev'else ob(1121,'docs'))[h[:,0]]
        union.extend(doc.tolist())
    for k,rows in y.items():
        a=old if k=='previous'else data[k]
        if k!='previous':examine(name,a,k,o)
        loc={tuple(r):i for i,r in enumerate(data['union'])}
        ix=np.array([loc[tuple(row)]for row in a])
        assert rows==[u if v else None for u,v in zip(data['surface'][ix].tolist(),data['keep'][ix].all(1),strict=True)]
        lookup={tuple(t):i for i,t in enumerate(a)}
        j=np.array([lookup.get(tuple(row),-1)for row in h]);good=j>=0
        out=np.array([row if row else ['']*3 for row in rows]);present=np.array([row is not None for row in rows])
        hit=good&(out[j]==Y).all(1)
        if name=='swap':
            scores[k]=dict(n=82,roles=int(good.reshape(-1,2).all(1).sum()),both=int(hit.reshape(-1,2).all(1).sum()),each=hit.reshape(-1,2).sum(0).tolist())
            if k=='tree_normal':xt['swaps']=[Y.reshape(-1,2,3)[i].tolist() for i in np.where(hit.reshape(-1,2).all(1))[0][:5]]
            continue
        control=np.isin(h[:,2],a[:,2]);assert not (good&~control).any()
        idx={row[2]:i for i,row in enumerate(a)}
        matched=np.array([idx.get(c,-1)for c in h[:,2]])
        def sub(m):return [int(m.sum()),int(control[m].sum()),int(good[m].sum()),int(hit[m].sum())]
        masks=dict(all=far|~far,far=far,near=~far,long=long,front=h[:,3]<h[:,2],multiple=mult,novel=ar(1124,name)['novel'])
        counts={label:sub(m) for label,m in masks.items()}
        counts.update(selected=len(a),emitted=int(present.sum()),false=int(len(a)-control.sum()),wrong=int((control&~good).sum()),miss=int((~control).sum()),
            abstain=int((good&~present[j]).sum()),word_error=int((good&present[j]&~hit).sum()),
            role_f1=2*float(good.sum())/(len(h)+len(a)),f1=2*float(hit.sum())/(len(h)+present.sum()))
        scores[k]=counts;direct[k]=np.column_stack([good,hit]).astype(int)
        if k=='tree_normal':
            for title,b in [('error',good&present[j]&~hit),('binding',control&~good),('far_success',far&hit)]:
                xt[title]=[dict(ref=Y[i].tolist(),output=rows[matched[i]],found=W[a[matched[i],1:]].tolist())for i in np.where(b)[0][:16]]
    if name!='swap':
        assert scores['previous']['all'][2:]==([385,335]if name=='dev'else [330,280])
        for k,v in direct.items():joint.setdefault(k,[]).append(v)
    results[name]=scores;examples[name]=xt
test={}
M={k:np.concatenate(v)for k,v in joint.items()}
for k in ('previous','roles_normal','tree_noP','tree_noC','tree_rotateC'):
    delta=M['tree_normal']-M[k]
    test[k]=[ci(u,union)for u in delta.T]
guard()
summary=dict(plan=r['plan_SHA'],sha=r['exports'],updates=r['updates'],calls=r['calls'],seconds=r['seconds'],train=trajectory,panel=results,document_resampling=test)
assert not E.exists();E.mkdir()
for k,data in [('results',summary),('verification',audit),('local_examples',examples)]:
    file=E/(k+'.json')
    with file.open('x') as f:json.dump(data,f,indent=1,allow_nan=False)
    print(k,sha(file))
print(test)
