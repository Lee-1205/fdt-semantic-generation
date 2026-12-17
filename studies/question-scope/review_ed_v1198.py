"""V1198. Matched-name assessment. Post-hoc only."""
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
E=Path('../outputs/FDT_QUESTION_SCOPE_20261217_evidence')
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
for i in (1195,1196,1197):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i==1187)
    p=ob(i,'proposal')
    if i!=1187:assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))

for i in (1196,1197):
    paths=ob(i,'proposal')['files']
    assert not any('targets.json'in f or 'audit.npz'in f for f in paths)
    if i==1197:assert not any('source.json'in f or 'tags.npz'in f for f in paths)
for k,v in read(E/'end.json')['pins'].items():assert sha(E/k)==v
w=ob(1195,'source');lab=ob(1195,'targets')
assert len(w)==len(lab)==len(set(map(tuple,w)))==1152
n=18;off=np.r_[0,np.cumsum(list(map(len,w)))];g=ob(1094,'grammar')
T=g['tags']
names=w[:n];names=[s[1]for s in names]
assert len(set(names))==18 and all(x.lower()not in g['seen'] for x in names)
gold=[];slot=[]
for i,s in enumerate(w):
    a=int(s[0]=='Why')+1;b=a+1+int('not'in s)
    assert s[a]==names[i%n] and s[:a]+s[a+1:]==w[i-i%n][:a]+w[i-i%n][a+1:]
    assert s[b+1]=='the'and s[-1]=='?'and len(s)==b+4
    h=[i,a+off[i],b+off[i],b+2+off[i]]
    gold.append(h);slot.append(a)
    y=lab[i]['events'][0]
    assert np.array_equal(h[1:]-off[i],y['head']) and y['expect']==[v.lower()for v in s[:-1]]
    assert lab[i]['base']==i//n
gold=np.array(gold);tags=ar(1196,'tags')
assert np.array_equal(tags['loc'],gold[:,1])
subset=np.arange(len(w))%n>=12
neg=np.array(['not'in s for s in w])
slices={'all':np.ones(len(w),bool),'seen_names':~subset,'reserved_names':subset,'positive':~neg,'negative':neg}
out={};hit={};margins={}
for arm in ('base','gated','neutral'):
    guard()
    a=ar(1196,arm+'_audit');z=ar(1196,arm+'_packet')
    assert set(z)=={'P','kind','offset','neg','modes','backup','clitic'}
    assert np.array_equal(a['o'],off)and np.array_equal(a['tags'],tags['base'if arm=='base'else'gated'])
    score=a['logit'][gold[:,2]];margins[arm]=score
    assert np.isfinite(score).all()
    t=a['h'];ids=t[:,0]
    assert len(set(ids))==len(t)
    assert np.array_equal(t,gold[ids])and np.array_equal(np.flatnonzero(score>=np.log(3)),ids)
    good=np.zeros(len(w),bool)
    q=ob(1197,arm+'_canonical');rev=ob(1197,arm+'_counter')
    assert q['order']==rev['order']
    for j,i in enumerate(ids):
        l,r=z['offset'][j:j+2];seq=l+np.asarray(q['order'][j]);s=w[i]
        assert sorted(seq)==list(range(l,r))and np.array_equal(a['site'][seq],np.arange(off[i],off[i+1]-1))
        assert z['kind'][l:l+3].tolist()==[0,1,2]
        p=[v.lower()for v in s[:-1]]
        for data in (q,rev):
            assert [data['values'][u]for u in seq]==p and data['out'][j]==' '.join(p)
            p[slot[i]],p[-1]=p[-1],p[slot[i]]
        good[i]=True
    hit[arm]=good
    nn=a['tags'][gold[:,1]]==T.index('NNP')
    out[arm]=dict(by_index=good.reshape(-1,n).sum(0).tolist(),panels={k:dict(total=int(h.sum()),correct=int(good[h].sum()),nn=int(nn[h].sum()),nn_missed=int((nn&~good&h).sum()),switches=int(np.any(good.reshape(-1,n)!=good.reshape(-1,n)[:,:1],axis=1).sum()) if k=='all'else None)for k,h in slices.items()})
v=ar(1196,'gated_packet');x=ar(1196,'neutral_packet')
def ordered(arm):return {i:j for j,(i,*_) in enumerate(ar(1196,arm+'_audit')['h'])}
a=ordered('gated');b=ordered('neutral');shared=set(a)&set(b)
for i in shared:
    l,r=v['offset'][a[i]:a[i]+2];u,t=x['offset'][b[i]:b[i]+2]
    assert all(np.array_equal(v[k][l:r],x[k][u:t])for k in ('P','backup','neg','clitic','kind'))
    assert np.array_equal(v['modes'][a[i]],x['modes'][b[i]])
net=hit['neutral'].astype(int)-hit['gated']
out['intervention']=dict(shared=len(shared),gain=int((net>0).sum()),loss=int((net<0).sum()),delta=int(net.sum()),
     score_shift_median=round(float(np.median(margins['neutral']-margins['gated'])),6),
     cases_with_higher_score=int((margins['neutral']>margins['gated']).sum()))
out['evidence']=dict(complete_sets=len(w)//n,total=len(w),width=n)
print(out)
write('names',out)
write('verified',dict(sources={k.name:sha(k) for k in Path('scripts').glob('*_ed_v11*.py') if k.stem.split('_v')[-1].isdigit() and 1184<=int(k.stem.split('_v')[-1])<=1198},checks=checks,pins={k.name:sha(k)for k in E.glob('*.json')},model_calls=0))
