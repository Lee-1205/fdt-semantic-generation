"""V1533. Re-score only saved packets and outputs. No forward calls."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>105*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_CLAUSE_SIMILARITY_20261221_evidence')
os.environ['OPENBLAS_NUM_THREADS']='1'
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
for i in range(1530,1533):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i!=1531:assert not any(k.endswith(('wordnet31.zip','tests.npz'))for k in p['files'])
    assert not any('simlex'in k.lower() or k.endswith('.conllu') for k in p['files'])
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))


summary={}
def simlex():
    from csv import DictReader
    path=Path('research/artifacts/ed_simlex_dec21/SimLex-999.txt')
    assert sha(path)=='065b7f0406494d7daece5b51b38d67f34801fb3e130c319e533fea7661875b73'
    rows=list(DictReader(path.read_text(encoding='utf8').splitlines(),delimiter='\t'))
    assert len(rows)==999
    v=ar(1528,'vectors');keys=ob(1096,'roots')
    index={w:i for i,w in enumerate(keys)}
    ix=np.asarray([[index.get(r[k].lower(),-1)for k in ('word1','word2')]for r in rows])
    keep=ix.min(1)>=0
    a,b=ix[keep].T
    pos=np.array([r['POS']for r in rows]);high=np.array([int(r['SimAssoc333'])for r in rows])[keep]>0
    Y=np.array([float(r['SimLex999'])for r in rows])[keep];assoc=np.array([float(r['Assoc(USF)'])for r in rows])[keep]
    def rank(x):
        _,inv,cnt=np.unique(x,return_counts=True,return_inverse=True)
        return (cnt.cumsum()-.5*(cnt-1))[inv.reshape(-1)]
    def rho(x,y):return float(np.corrcoef(rank(x),rank(y))[0,1])
    rng=np.random.default_rng(1529)
    train=ar(1530,'maps')['fit']
    v.update(predict=ar(1530,'predict')['Z'],shuffled=ar(1530,'shuffled')['Z'],target=ar(1096,'model')['lex'])
    v.update(ordered=ar(1532,'ordered')['Z'],ordered_shuffle=ar(1532,'shuffle')['Z'])
    summary={}
    for title,V in v.items():
        if title=='weight':continue
        guard()
        if title=='membership':
            sites,remap=np.unique(np.r_[a,b],return_inverse=True)
            Z=np.zeros((len(sites),1024),'f')
            Z[np.arange(len(sites))[:,None],V[sites]]=v['weight'][sites]
            Z=Z[remap].reshape(2,len(a),-1)
        else:Z=V[np.stack([a,b])]
        Z=Z.astype('d');Z/=np.maximum(np.linalg.norm(Z,axis=-1,keepdims=True),1.e-10)
        sim=(Z[0]*Z[1]).sum(1)
        summary[title]={}
        for c in ['all','V','N','A','strong_association','unseen','unseen_verb','unseen_noun']:
            m=high if c=='strong_association'else pos[keep]==c if c!='all'else np.ones(len(a),'?')
            if c.startswith('unseen'):
                m=~train[a]&~train[b]
                if c!='unseen':m&=pos[keep]==c.split('_')[1][0].upper()
            results=dict(n=m.sum(),rho=rho(sim[m],Y[m]),association=rho(sim[m],assoc[m])if np.ptp(assoc[m])else None)
            if c in ('V','N','A'):
                # Descriptive permutation band. Word reuse invalidates independent-pair error bars.
                ref=[rho(sim[m],rng.permutation(Y[m]))for _ in range(249)]
                results['shuffle95']=np.quantile(ref,[.025,.975])
            summary[title][c]=results
    return dict(total=dict(Counter(pos.tolist())),covered=dict(Counter(pos[keep].tolist())),unique=len(set(np.r_[a,b])),n=int(keep.sum()),scores=summary)
summary['simlex']=simlex()
def contrast():
    from collections import Counter
    x=ar(1528,'vectors')
    x={k:x[k]for k in ('prior','residual','lexical')}
    x.update(predict=ar(1530,'predict')['Z'],shuffled=ar(1530,'shuffled')['Z'],target=ar(1096,'model')['lex'])
    x.update(ordered=ar(1532,'ordered')['Z'],ordered_shuffle=ar(1532,'shuffle')['Z'])
    out={}
    for p in ('verb','noun','adj'):
        guard()
        a,b,c,d=ar(1531,p)['tests'].T
        word,idx,num=np.unique(a,return_inverse=True,return_counts=True)
        res=dict(tests=len(a),heads=len(word),values={})
        for title,V in x.items():
            guard()
            def similarity(u):return (V[a]*V[u]).sum(1)
            mate=similarity(b)
            def report(q):
                delta=mate-similarity(q)
                mean=np.bincount(idx.reshape(-1),weights=np.where(abs(delta)<1.e-6,.5,delta>0))/num
                return float(mean.mean())
            res['values'][title]=[report(c),report(d)]
        out[p]=res
    return out
summary['wordnet']=contrast()

summary['ordered']=ob(1532,'report')
p=ar(1528,'vectors')
for v,m,x,names in [(1530,'maps','prior',['predict','shuffled']),(1532,'maps','residual',['ordered','shuffle'])]:
    U=ar(v,m)
    for k in names:
        guard()
        Y=p[x]@U[k]
        norm=np.maximum(np.linalg.norm(Y,axis=1,keepdims=True),1.e-7)
        assert np.allclose(Y/norm,ar(v,k)['Z'],atol=2.e-6)
assert not any(k.endswith('tests.npz') for k in ob(1532,'proposal')['files'])
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==3
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
