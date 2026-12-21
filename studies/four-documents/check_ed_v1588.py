"""V1588. Post-hoc paired randomization on the stored graph. No fitted parameters."""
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>102*2**30+512*2**20+22*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==200 and plan['solve_cap']==0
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

from read_ed_v1102 import unit
def compare():
    z=dict(load(1587,'graph'));a=dict(load(1584,'groups'))
    assert np.array_equal(z['positions'],a['positions'])
    h=z['empty'].item();vec=z['basis'];bucket=z['bucket']
    t=a['quad'];n=len(t)
    q=z['near'][t];r=q.copy()
    for j in range(4):
        self=q[:,j].reshape(n,10)
        other=np.delete(q,j,axis=1).reshape(n,30)
        remove=(self[:,:,None]==other[:,None,:]).any(2)
        r[:,j][remove.reshape(n,2,5)]=h
    def expand(y):
        u,b=np.unique(y.reshape(-1,10),axis=0,return_inverse=True)
        return u.reshape(-1,2,5),b.reshape(n,4)
    u,f=expand(q);v,g=expand(r)
    combined=np.vstack([u,v]);weights=np.arange(1,6,dtype='f')**(-.45)
    order=np.argsort(bucket,kind='stable');rng=np.random.default_rng(1587)
    def compare4(X):
        a,b,c,d=X.transpose(1,0,2)
        dot=lambda v,w:np.einsum('ij,ij->i',v,w)
        scores=np.column_stack((dot(a,b)+dot(c,d),dot(a,c)+dot(b,d),dot(a,d)+dot(b,c)))
        ok=scores>=scores.max(1,keepdims=True)-1e-6
        return ok[:,0]/ok.sum(1)
    count=np.zeros((200,2,n),'f');changes=[];saved=[]
    for k in range(200):
        tick()
        mapping=np.arange(len(vec))
        if k:mapping[order]=np.lexsort((rng.random(len(order)),bucket))
        assert np.array_equal(bucket[mapping],bucket)and mapping[h]==h
        changes.append(float((mapping!=np.arange(len(vec))).mean()))
        V=vec[mapping]
        X=np.zeros((len(combined),2,96),'f')
        for j in range(5):
            X+=weights[j]*V[combined[:,:,j]]
        x=unit(unit(X.reshape(-1,96)).reshape(-1,192))
        for b,(ids,C) in enumerate(((f,x[:len(u)]),(g,x[len(u):]))):
            count[k,b]=compare4(C[ids])
            if k==0:saved.append(C.astype('f2'))
    save('paired',hits=count,change=np.array(changes),left=saved[0],right=saved[1],fi=f,gi=g,
        intact=(r==q).all((1,2,3)),remaining=(r!=h).sum((2,3)))
    record('counts',dict(cases=n,original=len(u),stripped=len(v),permutations=199,changed=float(np.mean(changes[1:])),intact=int((r==q).all((1,2,3)).sum())))
compare()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
