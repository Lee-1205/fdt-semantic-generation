"""V1261. Verify intervention and held root regressions. Re-score on all earlier masks."""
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
E=Path('../outputs/FDT_OUTPUT_TRANSFER_20261217_evidence')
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
for i in (1258,1259):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i in (1247,1249))
    p=ob(i,'proposal')
    if i not in (1247,1249):assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))

assert sha(E/'verified.json')=='5def02d0a3cc4e8452e409029fce64fda1a127094185156cd060dd726266ba05'
prior=read(E/'verified.json')
for k,h in prior['pins'].items():assert sha(E/k)==h
assert not any(x in s for x in ('targets.npz','vocab.json','score.npz','audit.npz','contrasts.npz','keys.json','choice.npz','diagnostic.npz')for s in ob(1259,'proposal')['files'])
pred=ar(1259,'pred');pred['raw_branch']=pred.pop('base');pred['base']=ar(1233,'pred')['true']
rt=ar(1255,'pred');missing=rt['missing'];pred['coverage']=rt['coverage']
m=ar(1104,'score');Y=m['reference'];at=m['at'];docs=m['doc']
V=ob(1101,'vocab');labels=np.asarray(V+['']);goldtext=labels[Y]
assert all(np.array_equal(x[rt['missing']<=0],rt['coverage'][rt['missing']<=0])for k,x in pred.items()if k!='base')
assert np.array_equal(pred['raw_branch'][rt['missing']>0],pred['base'][rt['missing']>0])
vals={k:labels[q[at]]==goldtext for k,q in pred.items()}
f=ar(1100,'dev_audit')['family'];train=ar(1100,'fit_audit')['family'][ar(1101,'targets')['at']]
rng=np.random.default_rng(1260)
def summarize(data,mask,ids):
    guard()
    n=int(mask.sum())
    groups,rev,cnt=np.unique(ids[mask],return_inverse=True,return_counts=True)
    delta={}
    hits={k:int(x[mask].sum())for k,x in data.items()}
    cols=[('quarter','base'),('zero','base'),('quarter','coverage'),('zero','coverage')]
    a=np.stack([data[x][mask].astype(int)-data[y][mask]for x,y in cols],axis=1)
    base=np.zeros((len(cnt),len(cols)),'i')
    np.add.at(base,rev.reshape(-1),a)
    samples=[]
    for j in range(30):
        draw=rng.integers(0,len(cnt),(100,len(cnt)))
        samples.append(100*base[draw].sum(1)/cnt[draw].sum(1,keepdims=True))
    ci=np.percentile(np.vstack(samples),[2.5,97.5],axis=0)
    for j,(x,y)in enumerate(cols):
        delta[x+'_'+y]=dict(gain=int((a[:,j]>0).sum()),loss=int((a[:,j]<0).sum()),ci=ci[:,j].tolist())
        assert hits[x]-hits[y]==int(a[:,j].sum())
    return dict(n=n,hits=hits,delta=delta,groups=len(groups))
top={k:summarize(vals,m[k],docs)for k in ('all','supported','withheld_supported','strict_novel_supported','fit_seen','ambiguous','unknown_input','swap_different')}
idx=ar(1105,'diagnostic');a,b=idx['a'],idx['b']
assert np.array_equal(a,at[m['swap_different']]) and np.array_equal(f[a],f[b]) and np.array_equal(missing[a],missing[b])
ref=np.full(len(f),-1);ref[at]=np.arange(len(at))
i,j=ref[a],ref[b]
assert np.all((i>=0)&(j>=0)&(Y[i]!=Y[j])&(Y[i]>=0)&(Y[j]>=0))
held=~np.isin(f[a],train)

P=read(E/'scores.json')
pairval={k:x[i]&x[j]for k,x in vals.items()}
pairs={}
for name,t in [('all',a>=0),('seen',~held),('excluded',held)]:
    r=summarize(pairval,t,f[a])
    r['changes']={k:int(((q[a]!=q[b])&t).sum())for k,q in pred.items()}
    r['correct_roots']={k:len(set(f[a][t&x]))for k,x in pairval.items()}
    pairs[name]=r
bad=held&pairval['base']&~pairval['coverage']
assert bad.sum()==2 and len(set(f[a][bad]))==1 and pairval['zero'][bad].all()
assert not (held&pairval['zero']&~pairval['base']).any()
decomp=ob(1258,'decomposition')
for row in ('all','excluded'):
    assert all(pairs[row]['hits'][k]==P['pairs'][row]['hits'][k]for k in ('base','coverage'))
for row in top:
    assert all(top[row]['hits'][k]==P['top'][row]['hits'][k]for k in ('base','coverage'))
for col in ('seen','excluded'):
    for k in ('base','coverage'):
        s=decomp['panels']['raw'if k=='base'else k][col]
        assert s['both']==pairs[col]['hits'][k]and s['changed']==pairs[col]['changes'][k]
tot=decomp['mean_margins']
assert np.allclose(sum(np.array(tot[k])for k in ('calibration','frequency','grammar','prior','context')),tot['combined'])
guard()
write('repair',dict(top=top,pairs=pairs,lost=int(bad.sum()),restored=int(sum(pairval['zero'][bad])),decomposition=decomp))
write('audited',checks)
src={p.name:sha(p)for p in Path('scripts').glob('*_ed_v12*.py')if re.search(r'_ed_v12(58|59|61)\.py$',p.name)}
write('closure',dict(sources=src,pins={k:sha(E/k)for k in ['verified.json','repair.json','audited.json']}))
print(sha(E/'closure.json'),top['supported']['hits'],pairs['excluded']['hits'])
