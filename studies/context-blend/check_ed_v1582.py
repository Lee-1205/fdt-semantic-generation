"""V1582. Measure projection batch sensitivity before adjudicating residual context on the historical stream."""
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
    assert free>105*2**30+110*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==438 and plan['solve_cap']==0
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
def inspect():
    # Same 24-address budget. No annotation or lexical identity is used.
    z=load(1579,'raw')['values']
    bases=load(1539,'replay')['D']
    assert z.shape==(28375,96)
    stability=[]
    for step in (0,1,8):
        D=unit(bases[step,:,96:]);gram=D@D.T
        x=np.zeros((len(z),3,96),'f')
        info=np.zeros((len(z),2,3),'f')
        for i in range(0,len(z),256):
            tick()
            sl=slice(i,i+256);q=z[sl];s=unit(q)@D.T
            a=unit(np.maximum(s-.12,0))
            ix=np.argpartition(-a,23,axis=1)[:,:24];ix.sort(1)
            w=np.take_along_axis(a,ix,axis=1).astype('f2').astype('f')
            # Residual pursuit excludes reused addresses at each step.
            chosen=np.zeros_like(s,dtype=bool);rows=np.arange(len(q))
            ids=np.zeros_like(ix);val=np.zeros_like(w)
            for j in range(24):
                s[chosen]=-np.inf
                k=s.argmax(1);wt=np.maximum(s[rows,k],0)
                chosen[rows,k]=True;ids[:,j]=k;val[:,j]=wt
                s-=wt[:,None]*gram[k]
            for j,(addr,mass)in enumerate([(ix,w),(ids,unit(val).astype('f2').astype('f'))]):
                u=unit(np.einsum('ij,ijk->ik',mass,D[addr]))
                x[sl,j]=u
                inner=gram[addr[:,:,None],addr[:,None,:]]
                ww=mass[:,:,None]*mass[:,None,:]
                np.einsum('ijj->ij',ww)[:]=0
                info[sl,j,0]=(ww*inner).sum((1,2))/np.maximum(ww.sum((1,2)),1.e-8)
                info[sl,j,1]=(q*u).sum(1)
                info[sl,j,2]=(mass>0).sum(1)
            x[sl,2]=unit(a@D)
        assert np.isfinite(x).all()and np.isfinite(info).all()
        archived=load(1579,'stage'+str(step))['values']
        # Evaluate changes instead of assuming subsetting commutes with the GEMM shape,
        # top-k ties and half quantization. Archived channel remains the official control.
        def differences(a,b):
            err=np.max(abs(a-b),1)
            return [float(err.max()),int((err>1e-5).sum()),int((err>.001).sum()),int((err>.01).sum())]
        baseline=unit(z)
        buf=np.empty_like(x[:,0])
        for j in range(0,len(z),1024):
            tick()
            sl=slice(j,j+1024)
            u=unit(np.maximum(baseline[sl]@D.T-.12,0))
            ix=np.argpartition(-u,23,axis=1)[:,:24];ix.sort(1)
            w=np.take_along_axis(u,ix,axis=1).astype('f2').astype('f')
            buf[sl]=unit(np.einsum('ij,ijk->ik',w,D[ix]))
        stability.append([differences(x[:,0],archived),differences(buf,archived),differences(x[:,0],buf)])
        save('compare'+str(step),values=x,information=info)
    record('protocol',dict(stability=stability,steps=[0,1,8],channels=['positive24','residual24','dense'],measure=['off_diag_cosine','alignment','nonzero'],
        primary='spelling macro cosine ordering on the same 6502-triplet development slice. Random initial basis as control. No fit.'))
inspect()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
