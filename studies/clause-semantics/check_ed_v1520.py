"""V1520. Isolate P and C at neural parser input, hold eligibility constant, rotate C within sentences."""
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
    assert free>105*2**30+105*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==175 and plan['solve_cap']==0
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

from event_ed_v1115 import states,language
from model_ed_v1146 import Binding
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1158)
torch.use_deterministic_algorithms(True)
f=Path('runs/ed_v1146_dec17/tree_1932.pt')
assert sha(f)=='f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048'
state=torch.load(f,weights_only=True,map_location='cpu')
assert state['cursor']==1932 and state['arm']=='tree'
net=Binding('tree').eval().requires_grad_(False)
net.load_state_dict(state['model'],strict=True)


@torch.inference_mode()
def capture(name,z,mode='full'):
    tick()
    U=states(z,load(1113,'bank')['B'],guard)
    if mode=='no_context':U['C'][:]=0
    if mode=='no_prior':U['P'][:]=0
    if mode=='grammar':
        U['P'][:]=0;U['C'][:]=0
    if mode=='rotated':
        # Rotate C within each sentence. No cross-document state transfer.
        dest=np.arange(U['o'][-1])
        for u,v in zip(U['o'][:-1],U['o'][1:]):dest[u:v]=np.roll(dest[u:v],1)
        U['C']=U['C'][dest]
    X=language(U);o=U['o'];L=np.diff(o);N=len(X);J=np.r_[0,np.cumsum(L.astype('i8')**2)]
    assert L.max()<=200 and N==o[-1] and X.shape==(N,337)
    F=np.full((N,70),np.nan,'f2');A=np.full((J[-1],3),np.nan,'f2')
    order=L.argsort(kind='stable')
    for a in range(0,len(L),64):
        tick();i=order[a:a+64];n=max(int(L[i].max()),2);b=len(i)
        idx=o[i,None]+np.arange(n)
        m=idx<o[i+1,None];flat=idx[m]
        y=np.zeros((b,n,337),'f');y[m]=X[flat]
        e,r,h,d,pos=net(torch.from_numpy(y),torch.from_numpy(m))
        h=h.softmax(-1);r=r.softmax(-1)
        t=torch.cat([e[:,:,None],h[:,:,:1],d.softmax(-1),pos.softmax(-1)],-1)
        F[flat]=t.numpy()[m]
        mn=m[:,:,None]&m[:,None,:]
        addr=J[i,None,None]+L[i,None,None]*np.arange(n)[None,:,None]+np.arange(n)
        A[addr[mn]]=torch.cat([h[:,:,1:,None],r.permute(0,2,3,1)],-1).numpy()[mn]
    assert np.isfinite(F).all() and np.isfinite(A).all() and np.allclose(F[:,2:53].astype('f').sum(1),1,atol=.001)
    save(name,o=o,g=z['g'],J=J,A=A,F=F)
    return dict(rows=len(L),tokens=N,pairs=int(J[-1]),batches=(len(L)+63)//64)
stats={}


from link_ed_v1463 import Evidence,design,route
fit=dict(load(1463,'fit'));classes=read(1144,'classes')
for n in ('source','contrast'):
    z=dict(load(1510,n+'_inputs'));tick()
    prior=states(z,load(1113,'bank')['B'],guard)['P']
    for mode in ('no_context','no_prior','grammar','rotated'):
        key=n+'_'+mode
        stats[key]=capture(key,z,mode)
        a=Evidence(dict(np.load(root/(key+'.npz'),allow_pickle=False)),classes)
        tick()
        t=route(a,design(a,prior,fit['M']),fit)
        assert np.array_equal(t['rows'][:,2],load(1510,n+'_links')['rows'][:,2])
        save(key+'_links',rows=t['rows'],select=t['score']>=fit['cut'],score=t['score'])
assert not torch.cuda.is_initialized() and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('report',stats)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
