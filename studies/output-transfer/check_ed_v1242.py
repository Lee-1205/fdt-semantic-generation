"""V1242. Learn shared input-output compatibility on four disjoint prior folds within TRAIN."""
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
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30+5*2**20 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==5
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



from compare_ed_v1242 import table,moments,matrix,residual,controls
from product_ed_v1232 import weights,features,ridge
def fit():
    r={k:i for i,k in enumerate(read(1096,'roots'))}
    j=np.asarray([r.get(k,-1)for k in read(1101,'vocab')])
    d=load(1096,'model')
    D=table(d['soft'][j],d['D']);D[j<0]=0
    A=load(1101,'targets');y=A['y']
    X=load(1107,'fit')['X'];Z=features(X,dict(load(1231,'basis')),'true',weights())
    f=np.unique(X[:,9:201],axis=0,return_inverse=True)[1].reshape(-1)
    folds=np.random.default_rng(1242).permutation(f.max()+1)%4
    assert len(folds)==3558
    rows=[];freq=np.bincount(y)
    def prior(mask):
        C=np.zeros((9,1662),'d');np.add.at(C,(X[mask,:9].argmax(1),y[mask]),1.)
        return moments(None,None,C),np.log1p(C.sum(0)).astype('f')
    # Cross-fit the base reader by basic fuzzy pattern. The common supervised
    # context transform is fixed upstream and already saw training contrasts.
    for k in range(4):
        guard()
        train=folds[f]!=k;t=np.flatnonzero(~train)
        assert not set(f[t])&set(f[train])
        W,b,err=ridge(Z[train],y[train],guard);G,fr=prior(train)
        for l in range(0,len(t),512):
            guard()
            h=t[l:l+512];v=y[h]
            s=Z[h]@W+b
            # Keep all competitors. Scores and logits are never used to inject a training label.
            q=[np.tanh(s*16)]
            q.extend(matrix(X[h],D,G,fr))
            F=np.stack(q,axis=2)
            # Aggregate score discrepancy moments for an all-class rank surrogate.
            dF=F[np.arange(len(h)),v,None,:]-F
            B=dF.reshape(-1,len(q)).astype('d')
            rows.append((B.T@B,B.sum(0),len(B)))
    L,R,n=map(sum,zip(*rows))
    assert n==len(y)*1662
    # The objective is mean (1 - delta @ coeff)^2 with diagonal penalty.
    alpha=np.linalg.solve(L+np.diag(.05*np.diag(L)),R)
    assert alpha[0]>0
    G,fr=prior(np.ones(len(X),bool))
    beta=(alpha[1:]/alpha[0]).astype('f')
    q=residual(X[:12],D,G,fr,beta)
    assert np.allclose(q,np.stack(list(matrix(X[:12],D,G,fr)),axis=-1)@beta,atol=2e-6)
    perm=controls(D,freq)
    assert sum(perm!=np.arange(len(perm)))==1402 and np.array_equal(perm[perm],np.arange(len(perm)))
    save('read',D=D,G=G,fr=fr,beta=beta,perm=perm)
    record('fit',dict(examples=len(y),comparisons=int(n-len(y)),folds=np.bincount(folds[f]).tolist(),
        alpha=alpha.tolist(),beta=beta.tolist(),changed=int(sum(perm!=np.arange(len(perm)))),
        median_count_gap=float(np.median(abs(freq-freq[perm]))),max_count_gap=int(abs(freq-freq[perm]).max()),
        unchanged_count=int((freq==freq[perm]).sum()),same_train=int(((X[:,9:201]*D[y]).sum(1)>.99999).sum())))
fit()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=12,solves=5,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
