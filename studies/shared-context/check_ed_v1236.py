"""V1236. Matched sign-permutation comparator and a controlled within-prior output loss. TRAIN data only. No examples retained in the learned maps."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==10 and plan['solve_cap']==5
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



from metric_ed_v1231 import code,learn
from product_ed_v1232 import features,weights,ridge
from pair_ed_v1108 import grouped
def train():
    X=load(1107,'fit')['X'];y=load(1101,'targets')['y'];T=load(1230,'pairs')
    t=T['train'].copy();w=T['weight']
    sg=np.random.default_rng(1236).integers(0,2,len(t)).astype(bool)
    old=t[sg].copy();t[sg,1]=old[:,2];t[sg,2]=old[:,1]
    assert np.array_equal(np.sort(t,axis=1),np.sort(T['train'],axis=1))
    model=dict(load(1231,'basis'))
    model['control'],stats=learn(code(X),t,w,guard)
    h=weights();table={}
    Z=features(X,model,'control',h)
    table['control'],table['control_b'],stats['ols']=ridge(Z,y,guard)
    del Z
    # Compare a training-only paired loss on identical prior and grammatical mark.
    # All groups contribute in proportion to the number of competing labels per position.
    k=np.unique(X[:,:201],axis=0,return_inverse=True)[1].reshape(-1)
    count=np.bincount(k)[k]
    iy=np.unique(np.column_stack([k,y]),axis=0,return_inverse=True)[1].reshape(-1)
    d=count-np.bincount(iy)[iy]
    assert d.sum()==800178 and len(np.unique(k))==7966
    scale=len(y)/(d/count).sum()
    for label,key in [('true','paired'),('control','paired_control')]:
        Z=features(X,model,label,h)
        mu=Z.mean(0,dtype='d')
        L=np.zeros((1106,1106),'d');R=np.zeros((1662,1106),'d')
        for j in range(0,len(Z),1536):
            guard()
            u=Z[j:j+1536].astype('d')-mu
            L+=u.T@u
            np.add.at(R,y[j:j+len(u)],u)
        L.flat[::1107]+=3.
        # Block the graph operation to avoid transient double-precision copies.
        for j in range(201,1106,96):
            guard()
            sl=slice(j,min(j+96,1106))
            a,N,active=grouped(Z[:,sl].astype('d'),y,k)
            assert N==400089
            z=a*(scale/count)[:,None]
            assert np.max(abs(z.sum(0)))<1.e-6
            V=np.zeros((905,z.shape[1]),'d')
            for l in range(0,len(Z),2048):
                tmp=Z[l:l+2048,201:].astype('d')
                V+=tmp.T@z[l:l+len(tmp)]
            L[201:,sl]+=V
            np.add.at(R[:,sl],y,z)
        assert np.allclose(L,L.T,rtol=1e-6,atol=1e-6)
        guard();A=np.linalg.solve(L,R.T);err=float(np.linalg.norm(L@A-R.T)/np.linalg.norm(R))
        assert err<1.e-8
        table[key]=A.astype('f')
        table[key+'_b']=(np.bincount(y,minlength=1662)/len(y)-mu@A).astype('f')
        stats[key]=dict(residual=err,active=active,pairs=N)
        del Z
    save('maps',**table,projection=model['control'])
    record('stats',dict(info=stats,swapped=int(sg.sum()),scale=float(scale)))
train()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=10,solves=5,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
