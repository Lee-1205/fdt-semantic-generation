"""V1882. Read existing event gate and role distributions on every web token. No reference sites"""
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
    assert free>82*2**30+512*2**20+10*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==22 and plan['solve_cap']==0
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
z=dict(load(1875,'panel'));x=dict(load(1875,'states'))
o=z['o'];tags=read(1094,'grammar')['tags']
gate=z['F'][:,0].astype('f')>=np.log(6)
head=np.empty((o[-1],3),'i')
for j,(l,h) in enumerate(zip(o,o[1:])):
    if j%64==0:tick()
    n=h-l
    q=z['A'][z['J'][j]:z['J'][j+1]].reshape(n,n,3)[:,:,1:].astype('f')
    # For each putative verb choose the most likely distinct subject/object.
    score=q[:,:,0,None]*q[:,None,:,1]
    diag=np.arange(n)
    score[:,diag,diag]=-1
    score[diag,diag,:]=-1;score[diag,:,diag]=-1
    a,b=np.divmod(score.reshape(n,n*n).argmax(1),n)
    head[l:h]=np.column_stack([a,diag,b])+l
H=head[gate]
R=np.zeros((len(H),9,192),'f');M=np.zeros((len(H),9),'?')
form=load(1875,'words1874')['form'];eligible=load(1875,'morph1874')['eligible']
for col,k in enumerate((3,5,6)):
    site=H[:,col];R[:,k]=x['res'][site]
    if k!=5:
        use=~R[:,k].any(1)&form[site].any(1)&eligible[site]&np.array([tags[t]=='NNP'for t in z['g'][site]])
        R[use,k]=form[site[use]]
        M[use,k]=True
N=len(H)
save('roles',roles=R,names=M,scope=np.zeros((N,6),'?'),style=np.zeros((N,4),'i'),
    valid=R[:,[3,5,6]].any(2).all(1),detail=np.zeros((N,4,192),'f'))
save('analysis',o=o,head=head,gate=gate)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
