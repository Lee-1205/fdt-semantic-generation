"""V1351. Compare symmetric context with directional channels. Export for every token without labels or test sites."""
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
    assert free>108*2**30+180*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==6 and plan['solve_cap']==0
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
from components_ed_v1096 import unit
from combine_ed_v1097 import packet
from residual_ed_v1165 import project
q=dict(load(1096,'model'));d=dict(load(1100,'dev_audit'));g=dict(load(1100,'dev'))
off=load(900,'split')['offsets'][32229:];o=off-off[0]
x=d['family'];sid=np.repeat(np.arange(len(o)-1),np.diff(o))
assert len(x)==o[-1]==153559
idx=np.arange(len(x));D=unit(q['D'][:,96:])
count=q['counts'];lex=np.vstack([q['lex'],np.zeros((1,96),'f')])
w=np.r_[np.clip(np.log(count.sum()/np.maximum(count,1))-4,0,6),0].astype('f')
left=np.zeros((len(x),96),'f');right=np.zeros_like(left)
joint=np.zeros_like(left)
for k in (-1,1,-2,2,-3,3,-4,4,-5,5):
    guard()
    t=idx[(idx+k>=o[sid])&(idx+k<o[sid+1])]
    t=t[x[t]!=x[t+k]]
    side=left if k<0 else right
    for j in range(0,len(t),4096):
        u=t[j:j+4096];a=x[u+k];v=lex[a]*(w[a,None]/abs(k)**.45)
        side[u]+=v;joint[u]+=v
tick()
assert np.allclose(unit(joint),packet(q,x,o,guard),atol=2.e-6)
# Archive source-only representations first, do not access scoring positions or labels.
U=unit(joint);M=unit(left-right)
def compress(Y):
    tick()
    Z=np.zeros_like(Y)
    for j in range(0,len(Y),1024):
        guard()
        sl=slice(j,j+1024)
        A=unit(np.maximum(unit(Y[sl])@D.T-.12,0.))
        t=np.argpartition(-A,23,axis=1)[:,:24];t.sort(axis=1)
        Z[sl]=project(t,np.take_along_axis(A,t,axis=1).astype('f2'),D,guard)
    return Z
C=compress(U)
ref=project(g['c'],g['cw'],D,guard)
different=int((np.max(np.abs(C-ref),axis=1)>2.e-5).sum())
assert different<=4
C=ref
# Two lightweight alternatives. Compare before projection and after projection.
M2=compress(M)
L=compress(unit(left));R=compress(unit(right))
tick()
save('contrast',symmetric=U.astype('f2'),difference=M.astype('f2'),compressed=C.astype('f2'),signed=M2.astype('f2'),left=L.astype('f2'),right=R.astype('f2'))
record('audit',dict(n=len(x),different=different,both=int(((np.linalg.norm(left,axis=1)>0)&(np.linalg.norm(right,axis=1)>0)).sum()),width=96,full_sentences=len(o)-1))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
