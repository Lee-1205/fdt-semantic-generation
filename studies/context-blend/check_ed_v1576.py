"""V1576. Calibrate the reliability of context with natural training documents held out in five blocks."""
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
    assert free>105*2**30+48*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==185 and plan['solve_cap']==3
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

from calibrate_ed_v1576 import candidates,memory,design
from signed_ed_v1107 import features,neighbours
def fit():
    q=dict(load(1087,'train'));a=dict(load(1571,'audit'))
    t=q['src'][a['train']]==0;gloss=np.bincount(a['target'][~t],minlength=len(a['h']))
    pos=q['at'][a['train'][t]];y=a['target'][t]
    b=dict(load(1354,'boundaries'));o=b['o'];doc=b['doc'][np.searchsorted(o,pos,side='right')-1]
    z=dict(load(1100,'fit'));s=neighbours(z['mark'],o)
    B=load(1113,'bank')['B']
    keep=load(1100,'fit_audit')['family'][pos]==a['f'][y]
    pos=pos[keep];doc=doc[keep];y=y[keep]
    X=np.empty((len(y),594),'f')
    for k in range(0,len(y),512):
        tick()
        X[k:k+512]=features(z,o,s,pos[k:k+512],B)
    levels,group,cnt=np.unique(a['f'],return_inverse=True,return_counts=True);group=group.ravel()
    off=np.r_[0,cnt.cumsum()]
    docs,fold=np.unique(doc,return_inverse=True)
    F=np.random.default_rng(1576).permutation(len(docs))[fold.ravel()]%5
    delta=[];sites=[];freq=[];true=[]
    for k in range(5):
        tick()
        assert not set(doc[F==k])&set(doc[F!=k])
        M=memory(X[F!=k],y[F!=k],a['h'],gloss,tick)
        l=np.flatnonzero((F==k)&(cnt[group[y]]>1))
        i,j=candidates(group[y[l]],off)
        u=l[i];use=y[u]!=j;u=u[use];j=j[use]
        sites.append(u);freq.append(cnt[group[y[u]]]-1)
        true.append(y[u])
        for start in range(0,len(u),4096):
            tick()
            r=slice(start,start+4096)
            x=X[u[r]]
            delta.append(design(M,x,y[u[r]])-design(M,x,j[r]))
    A=np.vstack(delta);t=np.concatenate(true);u=np.concatenate(sites)
    wt=1./np.concatenate(freq)
    assert abs(wt.sum()-len(set(u)))<1.e-6
    # Each annotated position gets one vote, independent of its inventory size.
    wc=wt/np.maximum(1,np.bincount(y)[t])
    wc*=wt.sum()/wc.sum()
    coef=[]
    for w,d in [(wt,7),(wt,A.shape[1]),(.5*(wc+wt),A.shape[1])]:
        tick(1,1);x=A[:,:d]
        v=np.linalg.solve((x.T*w)@x+10*np.eye(d),w@x)
        coef.append(np.pad(v,(0,A.shape[1]-d)))
    M=memory(X,y,a['h'],gloss,tick)
    save('readout',**M,coef=np.stack(coef),o=off,valid=load(1571,'bank')['valid'])
    save('partition',positions=pos,fold=F,training=y,doc=doc)
    record('fit',dict(used=len(y),excluded=int((~keep).sum()),train_docs=len(docs),folds=np.bincount(F).tolist(),
       comparisons=len(A),ambiguous=len(set(u)),gloss=int(gloss.sum()),
       scope='fixed train-derived inventory. Only the natural evidence statistics are excluded by document. Selection of alternatives uses all training annotations.'))
fit()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
