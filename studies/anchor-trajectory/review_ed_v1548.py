"""V1548. Re-score only saved packets and outputs. No forward calls."""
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
E=Path('../outputs/FDT_DIRECTION_PROBE_20261221_evidence')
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
for i in range(1543,1548):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    p=ob(i,'proposal')
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    assert not any(k.endswith(('labels.json','audit.json','source.json','split.npz')) for k in p['files'])
    if i in (1545,1547):assert not any(k.endswith(('keys.json','rows.npz','grammar.json')) for k in p['files'])
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))



def summarize(pred,gt):
    hit=((pred*gt[:,None])>0).sum(0)
    rec=pred[gt>0][:,None,:];send=pred[gt<0][None,:,:]
    auc=((rec>send)+.5*(rec==send)).mean((0,1))
    return dict(correct=hit[0],toward_predicted=(pred[:,0]>0).sum(),toward_correct=(rec[:,0,0]>0).sum(),
      away_correct=(send[0,:,0]<0).sum(),null=hit[1:].mean(),perm=(hit>=hit[0]).mean(),auc=auc[0],perm_auc=(auc>=auc[0]).mean())
def score(i,k):
    guard();z=ar(i,'direction');names=np.array(ob(1096,'roots'))
    gt=ob(k,'labels');N=names[z['withheld']]
    assert sorted(N)==ob(i-2 if i==1545 else i-1,'excluded')
    order=gt['towards']+gt['away'];sub=np.array([list(N).index(s) for s in order])
    y=np.repeat([1,-1],10)
    hist=ar(1544,'usage')['hist']
    H=hist[z['withheld']][sub]
    assert np.array_equal(z['fit'],(~z['withheld'])&(hist.sum((1,2))>=12))
    def direct(counts):
        delta=counts[:,0]-counts[:,1]
        return dict(covered=(delta!=0).sum(),right=(delta*y>0).sum(),wrong=(delta*y<0).sum(),enough=(counts.sum(1)>=12).sum(),right_enough=((delta*y>0)&(counts.sum(1)>=12)).sum())
    out=dict(direct=direct(H.sum(2)),first=direct(H[:,:,0]),second=direct(H[:,:,1]))
    for key in ['prior','residual','lexical']:
        v=z[key+'_control'][sub]
        assert np.isfinite(v).all()
        # Recompute each reported probe metric from the saved out-of-fit scores.
        out[key]=dict(raw=summarize(v[:,:500],y))
        if i==1547:
            out[key]['centered']=summarize(v[:,500:],y)
            out[key]['moves']=[((v[:,0]*y<=0)&(v[:,500]*y>0)).sum(),((v[:,0]*y>0)&(v[:,500]*y<=0)).sum()]
    return out
summary=dict(training_data=ob(1544,'report'),initial=ob(1545,'report'),corrected=ob(1547,'report'),
   pilot=score(1545,1543),previous=score(1547,1543),added=score(1547,1546))
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==5
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
