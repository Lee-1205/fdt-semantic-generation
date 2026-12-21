"""V1570. Calibrate additive prior on disjoint root predictions with inner exclusions."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==260 and plan['solve_cap']==44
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


    from blend_ed_v1570 import fit_gate,parts,dispatch
    Y=y[sel].astype('d');group=np.column_stack([t['surface'][sel],t['family'][sel],fit['mark'][sel]])
    _,h=np.unique(group,axis=0,return_inverse=True);h=h.ravel()
    pos=np.bincount(h,weights=Y>0);neg=np.bincount(h,weights=Y<0)
    assert ((pos>0)&(neg>0)).sum()==392
    assert len(np.unique(np.column_stack([h,f]),axis=0))==len(pos)
    def balanced(y):return np.where(y>0,.5/(y>0).mean(),.5/(y<0).mean())
    def learn(use):
        y=Y[use];w=balanced(y)
        model={}
        for name,cols in [('j',slice(0,393)),('c',slice(201,297))]:
            tick(1,1)
            X=F[use,cols].astype('d');mu=w@X/len(X);X-=mu
            model['b'+name]=np.linalg.solve((X.T*w)@X+.25*np.eye(X.shape[1]),X.T@(w*y))
            model['m'+name]=mu
        return model
    models={};pred=np.zeros((len(g),8),'f');logs=[]
    # Five single exclusions and ten double exclusions are computed once.
    double={}
    for i in range(5):
        for j in range(i):
            model=learn((f!=i)&(f!=j))
            double[i,j]=parts(F[f==j],model)
            double[j,i]=parts(F[f==i],model)
    for i in range(6):
        selected=f!=i
        u=np.zeros((len(f),3))
        for j in range(5):
            if i==j:continue
            u[f==j]=double[i,j] if i<5 else parts(F[f==j],models[j])
        model=learn(selected)
        truth=Y[selected];w=balanced(truth)
        emphasis=np.where((pos[h]>0)&(neg[h]>0),1/np.maximum(np.where(Y>0,pos[h],neg[h]),1.),0)[selected]
        emphasis/=emphasis.mean()
        model['gate']=fit_gate(u[selected],truth,w,tick)
        model['diverse']=fit_gate(u[selected],truth,.5*(w+emphasis),tick)
        models[i]=model
        logs.append([int(selected.sum()),int((emphasis>0).sum())])
        if i==5:continue
        use=np.flatnonzero(g==i)
        for k in range(0,len(use),2048):
            tick()
            sites=use[k:k+2048]
            p=parts(raw[sites],model)
            z=dispatch(p,model['gate']);v2=dispatch(p,model['diverse'])
            pred[sites]=np.column_stack([z,v2[:,4:]])
    assert np.allclose(pred[:,0],old['score'][:,2],atol=1.e-6)
    assert np.allclose(pred[:,3],old['score'][:,1],atol=1.e-6)
    assert np.isfinite(pred).all()
    save('coeff',**{k:np.stack([m[k]for m in models.values()])for k in models[0]})
    save('diagnostic',values=pred)
    record('protocol',dict(rows=logs,methods=['full','half','zeroDirect','context','balanced','strength','diverse','strength2'],
       scope='first 5 = family-held. last = all train, only for independent output checks',
       compare='nested cross-fit with identical spelling and estimated family held. fixed half vs train only balanced or mixed 50 percent ambiguous-set weighting. No classifier threshold tuning.'))
predict()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
