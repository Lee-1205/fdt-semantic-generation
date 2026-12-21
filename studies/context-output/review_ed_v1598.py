"""V1598. Algebraic decomposition of stored feature scores. No model execution."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    sample=watch.check()
    assert sample['peak_private']<256*2**20 and sample['ram']>=10*2**30
    assert __debug__ and time.monotonic()-start<20 and shutil.disk_usage('.').free>101*2**30+513*2**20
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_CONTEXT_OUTPUT_20261221_evidence')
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
    assert len(b.encode('utf8'))<2**18
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)

def review():
    old=read(E/'verified.json')
    for name,h in old['files'].items():assert sha(E/(name+'.json'))==h
    R=read(E/'scores.json')
    pin=ob(1590,'proposal')['files']
    guard()
    def data(i,name,*keys):
        f=path(i,name+'.npz')
        assert extra[f] == pin.get(str(f.resolve()),R['evidence'].get(f.as_posix()))
        with np.load(f,allow_pickle=False)as z:return tuple(z[k] for k in keys)
    # Only numeric inputs to analysis. No text, output token, gold or pair ID.
    o,p,w=data(1573,'states','o','p','pw')
    B,=data(1113,'bank','B')
    bank,mass,valid=data(1571,'bank','o','mass','valid')
    reps,mu=data(1589,'prototype','neighbor','neighbor_center')
    sites,g,archive=data(1590,'inspect','sites','group','alternative')
    guard()
    def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
    D=unit(B[:,:96])
    U=unit(np.einsum('nk,nkd->nd',w.astype('f'),D[p]))
    first,verb,obj,det=sites.T
    assert np.array_equal(o[:-1],first) and np.all(g>=0)
    assert np.all((obj==det+2)&(det==verb+1)&np.isin(verb-first,[1,3])&np.isin(o[1:]-obj,[1,2]))
    neg=verb-first==3
    assert len(g)==80 and neg.sum()==40
    def term(location,dist):
        diff=(p[obj]!=p[location]).any(1)|(w[obj]!=w[location]).any(1)
        return U[location]*diff[:,None]/(dist**.45)
    # Window left of object at offsets -1..-3. The final slot is the verb.
    common=term(obj-1,1)+term(det,2)+term(verb,3)
    subject=term(first,4)
    aux=(term(verb-1,4)+term(np.maximum(first,verb-2),5))*neg[:,None]
    right=term(np.minimum(o[1:]-1,obj+1),1)
    assert np.all(right[o[1:]==obj+1]==0)
    def values(u):
        z=np.column_stack([unit(u),unit(right)])
        a=unit(z-mu);a[~z.any(1)]=0
        return a
    # Preserve all positive rows. Factorial changes only to the negative noun read.
    states=[values(common+subject*(~neg[:,None])+aux),values(common+subject*(~neg[:,None])),
            values(common+subject+aux),values(common+subject)]
    score=np.empty((len(g),len(states)),int)
    for i,group in enumerate(g):
        j=np.arange(bank[group],bank[group+1]);j=j[valid[j]]
        assert len(j)
        for b,F in enumerate(states):
            s=.5*np.log1p(mass[j])+6*np.einsum('ij,j->i',reps[j],F[i])
            assert np.isfinite(s).all()
            score[i,b]=j[s.argmax()]
    assert np.array_equal(score[:,0],archive[:,4])
    assert np.all(score[~neg]==score[~neg,:1])
    guard()
    # Only now pair the frozen selections, and grade the predefined alternatives.
    tr=ob(1572,'labels');v=ob(1096,'roots')
    other,=data(1571,'audit','other')
    idx={(k,b,m):i for i,(k,b,m,_,_)in enumerate(tr)}
    pos=np.flatnonzero(~neg);q=np.array([idx[k,b,1]for k,b,m,_,_ in tr if not m])
    assert np.array_equal(q,[idx[tr[i][0],tr[i][1],1]for i in pos])
    assert np.all(neg[q]) and np.array_equal(g[pos],g[q])
    assert np.array_equal(states[3][q],states[3][pos])
    assert (score[q,3]==score[pos,3]).all()
    assert all(y==tr[idx[k,b,1-m]][4]for k,b,m,_,y in tr)
    correct=np.array([[v[other[j]]in tr[i][4]for j in row]for i,row in enumerate(score)])
    assert np.array_equal(correct[:,0],[a['match']for a in R['authored']['examples']])
    mis=score[q]!=score[pos]
    d=score[q];z=correct[q];a=correct[pos,0]
    changes={name:int(np.sum(d[:,i]!=d[:,j]))for name,i,j in
        [('drop_subject_alone',3,1),('add_aux_alone',3,2),('drop_subject_given_aux',2,0),('add_aux_no_subject',1,0)]}
    partition=Counter((int(u),int(v))for u,v in mis[mis[:,0],1:3])
    result=dict(conditions=['original','omit_aux','restore_subject','align_roles'],replay=len(g),
        label_changes=mis.sum(0),neg_hits=z.sum(0),pos_hits=int(a.sum()),joint_hits=(z&a[:,None]).sum(0),
        positive_to_negative_loss=(a[:,None]&~z).sum(0),positive_to_negative_gain=(~a[:,None]&z).sum(0),
        all_changes=changes,of_eleven={k:partition[i,j] for i,j,k in [(1,0,'subject_only'),(0,1,'aux_only'),
          (1,1,'either'),(0,0,'joint_only')]},alignment_equal=int((states[3][q]==states[3][pos]).all(1).sum()))
    assert int(mis[:,0].sum())==sum(result['of_eleven'].values())==11
    for f,h in extra.items(): assert R['evidence'].get(f.as_posix(),pin.get(str(f.resolve())))==h
    return result
result=review()
guard()
write('factorial',dict(aggregates=result,review=sha(__file__),inputs={k.as_posix():v for k,v in extra.items()}))
print(result)
