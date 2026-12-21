"""V1866. Realization and destructive controls read numeric role fields only"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+24*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1400 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
from open_ed_v1834 import Output
from form_ed_v1831 import decode
net=Output(read,load)
def evaluate(src,i):
    q=dict(load(i,'packet'+str(src)))
    pred={}
    def emit(key,**kw):
        pred[key]=net.render(dict(q,**kw),tick)[0]
    emit('intact')
    s=q['style'].copy();s[:,1]=2-s[:,1]
    emit('voice',style=s)
    s=q['style'].copy();s[:,2]^=1
    emit('toggle',style=s)
    for col in (3,5,6):
        r=q['roles'].copy();r[:,col]=0
        emit('erase'+str(col),roles=r)
    r=q['roles'].copy();m=q['names'].copy()
    r[:,3]=np.roll(r[:,3],1,axis=0);m[:,3]=np.roll(m[:,3],1)
    emit('actor',roles=r,names=m)
    for key,col in [('time',8),('newactor',3),('number',None)]:
        r=q['roles'].copy()
        X=r[:,col] if col else q['number'].copy()
        take=X.any(1)
        if col==3:take&=q['names'][:,3]
        vals,ix=np.unique(X[take],axis=0,return_inverse=True)
        if len(vals)>1:
            X[take]=vals[(ix.ravel()+1)%len(vals)]
            emit(key,**(dict(roles=r) if col else dict(number=X)))
    record('generated'+str(src),pred)
def paired(src,i):
    q=dict(load(i,'packet'+str(src)))
    mask=q['names'][:,[3,6]].all(1)
    r=q['roles'].copy()
    r[mask,3],r[mask,6]=r[mask,6].copy(),r[mask,3].copy()
    y=net.render(dict(q,roles=r),tick)[0]
    r[mask,6]=r[mask,3]
    z=net.render(dict(q,roles=r),tick)[0]
    record('exchange'+str(src),dict(reverse=y,repeat=z))
for s in [1813,1827,1842,1853,1860]:
    evaluate(s,1865)
    if s>=1842:paired(s,1865)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
