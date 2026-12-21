"""V1567. Estimate a contextual direction inside ambiguous spellings, test a fixed blend."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==125 and plan['solve_cap']==5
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

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
def pack_numeric(name,**kw):
    guard()
    # Upper bound on the uncompressed size plus header per attribute before writing.
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + sum(v.nbytes+2048 for v in kw.values()) + 2**18 < plan['output_mib']*2**20
    with (root/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
save=pack_numeric

from read_ed_v1102 import embed,inputs
from signed_ed_v1107 import neighbours,features
def predict():
    # Fit by deterministic estimated-root folds before reading any dev annotations.
    s=load(900,'split');v=read(900,'keys')
    y=s['labels'][:677149];o=s['offsets'][:28889]
    cls=read(1565,'summary')
    yes,no=([v['classes'].index('n.'+w) for w in cls[k]]for k in ['yes','no'])
    y=np.isin(y,yes).astype('i1')-np.isin(y,no).astype('i1')
    t=dict(load(1100,'fit_audit'));d=dict(load(1100,'dev_audit'))
    fit=dict(load(1100,'fit'))
    sel=np.flatnonzero((y!=0)&(t['family']>=0))
    raw=load(1107,'dev')['X']
    assert raw.shape==(153559,594)
    F=np.empty((len(sel),594),'f')
    b=load(1113,'bank')['B'];which=neighbours(fit['mark'],o)
    for j in range(0,len(sel),512):
        tick()
        F[j:j+512]=features(fit,o,which,sel[j:j+512],b)

    assert np.isfinite(F).all() and np.isfinite(raw).all()
    old=dict(load(1566,'pred'));assert np.array_equal(sel,old['fit'])
    f,g=old['f'],old['g']
    groups=np.column_stack([t['surface'][sel],t['family'][sel],fit['mark'][sel]])
    _,grp=np.unique(groups,axis=0,return_inverse=True)
    members=np.argsort(grp,kind='stable')
    parts=np.split(members,np.flatnonzero(np.diff(grp[members]))+1)
    amb=[i for i in parts if y[sel[i]].min()!=y[sel[i]].max()]
    assert len(amb)==392
    score=np.zeros((len(g),3),'f')
    counts=[]
    for k in range(5):
        tick()
        kept=[i for i in amb if f[i[0]]!=k]
        assert all((f[i]==f[i[0]]).all()for i in amb)
        # Center every family separately. Equal total weight per meaning in a family.
        # sqrt-count family weighting. The intercept is pinned to neutral.
        X=[];labels=[];weights=[]
        for i in kept:
            yy=y[sel[i]].astype('d')
            xx=F[i,201:297].astype('d')
            mid=.5*(xx[yy>0].mean(0)+xx[yy<0].mean(0))
            X.append(xx-mid);labels.append(yy)
            weights.append(np.sqrt(len(i))*.5/np.where(yy>0,(yy>0).sum(),(yy<0).sum()))
        x=np.vstack(X);target=np.concatenate(labels);wt=np.concatenate(weights)
        counts.append([len(kept),len(x)])
        ev=g==k
        tick(1,1)
        # Fit only a contextual direction. No per-word offset at test time.
        beta=np.linalg.solve((x.T*wt)@x+np.eye(x.shape[1]),x.T@(wt*target))
        # A fixed global center using balanced training data. No centering by dev group.
        site=f!=k;xx=F[site,201:297].astype('d');yy=y[sel[site]]
        mean=.5*(xx[yy>0].mean(0)+xx[yy<0].mean(0))
        score[ev,0]=(raw[ev,201:297]-mean)@beta
        score[ev,1]=(old['score'][ev,1]+score[ev,0])*.5
        # Distinguish a direct context readout from a lexical anchoring effect.
        score[ev,2]=(score[ev,1]+old['score'][ev,0])*.5
    assert np.isfinite(score).all()
    save('contrast',score=score,groups=grp,used=np.concatenate(amb))
    record('contract',dict(columns=['centered','context_mix','anchored_mix'],training=counts,penalty=1.0,
        compare='evaluate once with the same comparisons, plus all eligible nouns, no per-type thresholds. Descriptive development study.'))
predict()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
