"""V1568. Separate direct prior and interaction in the frozen joint diagnostic."""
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
    assert free>105*2**30+7*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==110 and plan['solve_cap']==5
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

    pieces=np.zeros((len(g),4),'d')
    errors=[]
    for k in range(5):
        seen=f!=k;ev=g==k
        truth=y[sel[seen]].astype('d')
        wt=np.where(truth>0,.5/(truth>0).mean(),.5/(truth<0).mean())
        tick(1,1)
        # Deterministic recovery of the diagnostic linear readout (not E/D).
        X=F[seen,:393].astype('d');mu=wt@X/len(X);X-=mu
        beta=np.linalg.solve((X.T*wt)@X+.25*np.eye(X.shape[1]),X.T@(truth*wt))
        # Center each component at its training mean. Interactions still see both inputs.
        for j,(a,b)in enumerate([(0,9),(9,201),(201,297),(297,393)]):
            guard()
            pieces[ev,j]=(raw[ev,a:b]-mu[a:b])@beta[a:b]
        errors.append(float(abs(pieces[ev].sum(1)-old['score'][ev,2]).max()))
    assert max(errors)<2.e-6
    save('components',parts=pieces)
    record('contract',dict(replay_error=errors,names=['form','prior','context','product'],
        intervention='scale only the centered additive prior block by 1, 0.5 or 0. Keep intercept allocation, form, context and interaction fixed. No tuning. Also remove centered form with prior for comparison.'))
predict()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
