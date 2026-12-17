"""V1105. Frozen readout mechanism on 2800 donor contrasts. Compare question-specific score differences post hoc only. Never generate an answer from two candidates."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from read_ed_v1102 import embed,inputs
sc=dict(load(1104,'score'))
a=sc['at'][sc['swap_different']]
pred=dict(load(1103,'pred'))
b=pred['swap_index'][a]
assert len(a)==2800
z=dict(load(1100,'dev'));r=dict(load(1102,'probe'));B=r['bank']
assert all(np.array_equal(z[k][a],z[k][b])for k in ['p','pw','mark'])
# All 1662 scores for both rows before reference read. Same features under swap.
def scores(ix):
    guard()
    chunks=[]
    for j in range(0,len(ix),512):
        u=ix[j:j+512]
        X=inputs(*embed(z,u,u,B))
        chunks.append(X@r['joint']+r['joint_b'])
    return np.vstack(chunks)
f=scores(a);g=scores(b)
assert np.array_equal(f.argmax(1),pred['joint'][a]) and np.array_equal(g.argmax(1),pred['swap'][a])
assert np.array_equal(pred['swap'][a],pred['joint'][b])
guard()
target=np.full(len(z['mark']),-1,'i');target[sc['at']]=sc['reference']
ya=target[a];yb=target[b];k=np.arange(len(a))
assert (ya>=0).all() and (yb>=0).all() and (ya!=yb).all()
def margin(x):return x[k,ya].astype(float)-x[k,yb].astype(float)
left=margin(f);right=margin(g);change=left-right
agree=(f.argmax(1)==ya)&(g.argmax(1)==yb)
both=(left>0)&(right<0)
opposite=(left<0)&(right>0)
meta=load(1100,'dev_audit');fam=meta['family'][a];surface=meta['surface']
assert np.array_equal(fam,meta['family'][b])
train=load(1100,'fit_audit')['family'][load(1101,'targets')['at']]
held=~np.isin(fam,train)
rng=np.random.default_rng(1105)
out={}
for name,u in [('all',fam>=0),('same_form',surface[a]==surface[b]),('seen',~held),('unseen',held),('both_held',sc['withheld'][sc['swap_different']])]:
    guard()
    if not u.any():continue
    roots,ix,ct=np.unique(fam[u],return_inverse=True,return_counts=True)
    val=(change[u]>0)+.5*(change[u]==0)
    rates=np.bincount(ix,weights=val)/ct
    means=np.concatenate([rng.choice(rates,(200,len(rates))).mean(1)for _ in range(15)])
    out[name]=dict(n=int(u.sum()),different_roots=len(roots),right=int((change[u]>0).sum()),tie=int((change[u]==0).sum()),average=float(val.mean()),
       macro=float(rates.mean()),macro_ci=np.quantile(means,[.025,.975]).tolist(),rank_both=int(both[u].sum()),
       rank_opposite=int(opposite[u].sum()),top_both=int(agree[u].sum()),median_delta=float(np.median(change[u])))
# Rows are directed and can overlap. Never use this table as an output generator.
assert int(agree.sum())==11
record('direction',out)
save('diagnostic',a=a,b=b,first=left,second=right,root=fam,correct=agree)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
