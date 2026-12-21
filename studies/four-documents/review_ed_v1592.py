"""V1592. Re-score only saved packets and outputs. No forward calls."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>102*2**30+512*2**20
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_FOUR_DOCUMENTS_20261221_evidence')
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
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
checks={};seen={}
for i in range(1584,1589):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i!=1584:assert not any(k.endswith(('labels.json','scoring.json','output.json')) for k in p['files'])
    if i in (1585,1586):assert not any(k.endswith(('source.json','rows.npz')) for k in p['files'])
    if i in (1586,1587):assert not any(k.endswith(('split.npz','_audit.npz','states.npz','analysis.npz')) for k in p['files'])
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))


def inspect_train():
    t=ar(1354,'objective');audit=ar(1354,'audit')
    q=ar(1585,'train')['quad']
    x=ob(923,'train_audit')['used']
    ix=np.searchsorted([r[0]for r in x],t['site'])
    assert [x[j][0]for j in ix]==t['site'].tolist()
    for j in [1,2,3,4,5,7]:
        v=np.array([x[i][j]for i in ix])[q]
        if j==2:
            assert np.array_equal(v,audit['sentence'][q])and np.all(np.diff(np.sort(v,1),axis=1)>0)
        elif j==1:
            assert np.array_equal(v,audit['doc'][q])
            assert np.all(np.diff(np.sort(v,1),axis=1)>0)
        else:assert (v==v[:,:1]).all()
    y=np.array([x[i][6]for i in ix])[q]
    assert (y[:,0]==y[:,1]).all() and(y[:,2]==y[:,3]).all()and(y[:,1]!=y[:,2]).all()
    assert np.array_equal(np.unique(q,axis=0),q)
    return ob(1585,'audit')
def eval4():
    a=ar(1584,'groups');t=a['quad'];w=a['word'];g=a['pair']
    idx=a['positions'];c=ar('946c','choice');assert np.array_equal(idx,c['test'])
    y=c['gold'][t]
    assert (y>=0).all()and np.all(y[:,0]==y[:,1])and np.all(y[:,2]==y[:,3])and np.all(y[:,0]!=y[:,2])
    dev=ar(1355,'boundaries');d=dev['doc'][np.searchsorted(dev['o'],idx[t],side='right')-1]
    assert not set(d.ravel())&set(ar(1354,'boundaries')['doc'])
    assert np.all(np.diff(np.sort(d,1),axis=1)>0)
    z=ar(1100,'dev');aux=ar(1100,'dev_audit')
    for v in (z['p'],z['pw'],z['mark'],aux['surface'],aux['family']):
        assert (v[idx[t]]==v[idx[t[:,:1]]]).all()
    assert np.array_equal(aux['surface'][idx[t[:,0]]],w)
    train=ar(1354,'audit')
    f=aux['family'][idx[t[:,0]]]
    assert np.array_equal(a['held'],~np.isin(w,train['surface'])&~np.isin(f,train['family']))
    win={};margins={}
    def compare(k,v):
        ok=v>=v.max(1,keepdims=True)-1.e-6
        win[k]=ok[:,0]/ok.sum(1);margins[k]=v[:,0]-v[:,1:].mean(1)
    def dots(k,data):
        guard()
        mat=data[t].astype('d')
        mat/=np.maximum(np.linalg.norm(mat,axis=2,keepdims=True),1.e-7)
        aa,b,c1,d1=mat.transpose(1,0,2)
        dot=lambda u,v:np.einsum('ij,ij->i',u,v)
        sim=np.column_stack((dot(aa,b)+dot(c1,d1),dot(aa,c1)+dot(b,d1),dot(aa,d1)+dot(b,c1)))
        assert np.max(abs(sim[:,0]-sim[:,1]-dot(aa-d1,b-c1)))<1e-10
        compare(k,sim)
    dots('kp',z['pw'][idx])
    ov=a['overlap'];compare('overlap',ov[:,:3]+ov[:,::-1][:,:3])
    assert np.all(win['kp']==1/3)and np.all(win['overlap'][a['equal']]==1/3)
    raw=ar(1579,'raw');assert np.array_equal(raw['pos'],idx)
    dots('raw',raw['values'])
    for i in range(9):dots('stage'+str(i),ar(1579,'stage'+str(i))['values'])
    v=ar(1582,'compare8')['values']
    dots('residual',v[:,1]);dots('dense',v[:,2])
    for i in [1233,1359]:
        for name,code in ar(i,'pred').items():
            if name.endswith('_code'):dots(str(i)+'_'+name[:-5],code[idx])
    pred=ar(1586,'pred');assert np.array_equal(pred.pop('pos'),idx)
    for k,x in pred.items():dots(k,x)
    assert np.isfinite(list(win.values())).all()
    def calc(m):
        guard()
        _,gi=np.unique(g[m],return_inverse=True)
        gi=gi.ravel()
        keys,ii=np.unique(w[m],return_inverse=True);ii=ii.ravel()
        n=len(keys)
        alpha=1/np.bincount(gi)[gi]
        denom=np.bincount(ii,weights=alpha)
        def byword(x):return np.bincount(ii,weights=alpha*x[m])/denom
        b={k:byword(v)for k,v in win.items()}
        rng=np.random.default_rng(1587);boot=rng.integers(n,size=(5000,n))
        def stats(x):
            return [x.mean(),*np.quantile(x[boot].mean(1),[.025,.975]),(x>1e-10).sum(),(x< -1e-10).sum()]
        metrics={k:[*stats(r)[:3],win[k][m].mean(),byword(margins[k]).mean()]for k,r in b.items()}
        diff={l+'-'+r:stats(b[l]-b[r])for l,r in [('stage8','kp'),('stage8','stage0'),('stage8','stage1'),('stage8','raw'),('residual','stage8'),('sides','wrong'),('sides','stage8'),('sides','near'),('sides','neighbor'),('sides','overlap'),('near','null'),('near','1359_near'),('neighbor','stage8'),('1359_doc','1359_sign'),('1233_true','1233_random')]}
        return dict(n=m.sum(),spellings=n,roots=len(np.unique(f[m])),pairs=len(np.unique(g[m])),docs=len(np.unique(d[m])),sites=len(np.unique(t[m])),measures=metrics,paired=diff)
    masks={k:a[k]for k in ['allrows','held','both','noun','verb','equal','none']}
    masks.update(held_equal=a['held']&a['equal'],seen=~a['held'],novel=c['novel'][t].all(1)&a['held'])
    return {k:calc(m)for k,m in masks.items()if m.any()}
summary=dict(train=inspect_train(),metrics=eval4(),guide='Measures: spelling macro after averaging within sense pair, resampled lower and upper, micro, macro margin. Paired: difference and interval, number positive and negative. Development only.')
def controls():
    a=ar(1584,'groups');z=ar(1588,'paired');t=a['quad']
    w=a['word'];g=a['pair'];n=len(g)
    old=ar(1586,'pred')['neighbor'][t]
    delta=abs(z['left'][z['fi']].astype('f')-old)
    assert delta.max()<.001
    assert len(z['hits'])==200 and z['hits'].shape[1:]==(2,n)
    masks={k:a[k]for k in ('allrows','held','noun','verb','equal','none')}
    masks.update(at_least_two=(z['remaining']>=2).all(1),intact=z['intact'])
    def score(m):
        guard()
        u,ix=np.unique(w[m],return_inverse=True);ix=ix.ravel()
        groups,pp=np.unique(g[m],return_inverse=True);pp=pp.ravel()
        wt=1/np.bincount(pp)[pp]
        wt/=np.bincount(ix,weights=wt)[ix]
        def single(matrix):
            obs=matrix[0];null=matrix[1:]
            value=(matrix[:,m]@wt)/len(u)
            excess=(obs-null.mean(0,dtype='d'))[m]
            effect=np.bincount(ix,weights=excess*wt)
            idx=np.random.default_rng(1588).integers(len(u),size=(5000,len(u)))
            return dict(actual=value[0],null=value[1:].mean(),interval=np.quantile(value[1:],[.025,.975]),
                difference=effect.mean(),bootstrap=np.quantile(effect[idx].mean(1),[.025,.975]),p=(value>=value[0]-1e-9).mean())
        return dict(rows=m.sum(),words=len(u),standard=single(z['hits'][:,0]),stripped=single(z['hits'][:,1]))
    return dict(stats=ob(1588,'counts'),diff=delta.max(),masks={k:score(m)for k,m in masks.items()if m.any()})
summary['randomization']=controls()
summary['preflight']={'1589':'Disk threshold prior to prepare, then available RAM at prepare entry. No owner or worker started.','1590':'not started','1591':'not started'}
summary['evidence']={str(k).replace(chr(92),'/'):v for k,v in extra.items()}
summary['evidence_bytes']=sum(p.stat().st_size for i in range(1584,1589) for p in art(i).rglob('*') if p.is_file())
summary['storage_only']=ob(1586,'checks')
summary['protocol']=ob(1584,'allocation')
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[1589,1590,1591],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==5
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),readback_inputs=len(extra),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
