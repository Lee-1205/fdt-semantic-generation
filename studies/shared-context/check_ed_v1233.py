"""V1233. All 153559 positions. No example lookup, candidate list, labels, priors from DEV or sentence text. Basis transplant within identical prior and mark."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==15 and plan['solve_cap']==0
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



from metric_ed_v1231 import transform
from product_ed_v1232 import features,weights
def run():
    X=load(1107,'dev')['X'];assert X.shape==(153559,594)
    model=dict(load(1231,'basis'));maps=dict(load(1232,'matrix'));w=weights()
    # Replicate the historical label-free permutation from input packets only.
    z=dict(load(1100,'dev'))
    finger=np.column_stack([z['p'],z['pw'].view(np.int16),z['mark']]).astype('<i2')
    s=finger.view('V'+str(finger.shape[1]*2)).reshape(-1)
    order=np.lexsort((np.random.default_rng(1103).random(len(s)),s))
    uniq=np.r_[0,1+np.flatnonzero(s[order[1:]]!=s[order[:-1]]),len(s)]
    swap=np.empty(len(s),'i');swap[order]=np.roll(order,1)
    swap[order[uniq[:-1]]]=order[uniq[1:]-1]
    assert np.array_equal(s,s[swap]) and np.array_equal(np.sort(swap),np.arange(len(s)))
    pred={}
    for name in ('true','random'):
        u=transform(X,model,name)
        assert np.isfinite(u).all()
        pred[name+'_code']=u.astype('f2')
        for arm in (['true','switch','absent']if name=='true'else['random']):
            chunks=[]
            for j in range(0,len(X),1024):
                guard()
                q=X[j:j+1024];T=features(q,model,name,w)
                assert np.array_equal(q,T[:,:594])
                if arm=='switch':
                    other=X[swap[j:j+len(q)]]
                    assert np.array_equal(other[:,:201],q[:,:201])
                    T[:,594:]=features(other,model,name,w)[:,594:]
                if arm=='absent':T[:,594:]=0
                y=T@maps[name]+maps[name+'_b']
                assert np.isfinite(y).all()
                chunks.append(y.argmax(1).astype('i2'))
            pred[arm]=np.concatenate(chunks)
        a=features(X[512:1536],model,name,w)
        assert np.array_equal((a@maps[name]+maps[name+'_b']).argmax(1),pred[name][512:1536])
    assert np.array_equal(pred['switch'][swap==np.arange(len(X))],pred['true'][swap==np.arange(len(X))])
    save('pred',**pred,swap=swap)
run()

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=14,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
