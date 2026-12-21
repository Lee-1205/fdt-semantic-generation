"""V1828. Diagnostic only. Distinguish actor loss from event loss with two fixed actor substitutions"""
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
    assert free>82*2**30+512*2**20+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==300 and plan['solve_cap']==0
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
# Counterfactual diagnostic only. No entity retrieval or ground truth.
# Rebind a single absent actor with two distinct codes from the closed vocabulary
# already observed in the VALID numeric packets. Leave rejected frames rejected.
from evidence_ed_v1817 import Output
net=Output(read,load)
p=dict(load(1825,'packet'))
x=p['roles']
assert x.shape[1:]==(9,192)
actors=np.unique(x[p['valid'],3],axis=0)
assert len(actors)==2 and actors.any(1).all()
single=(~p['valid'] & p['scope'][:,0] & ~x[:,3].any(1) & x[:,5].any(1)
    & x[:,6].any(1) & x[:,7].any(1) & x[:,8].any(1)
    & (p['number'].any(1)==p['required'][:,0]) & p['required'][:,1]
    & ~p['scope'][:,2] & ~p['detail'].any((1,2)))
changed=np.flatnonzero(single)
assert len(changed)>0
result={}
def emit(key,roles,valid,**kw):
    result[key]=net.render(dict(p,roles=roles,valid=valid,**kw),tick)[0]
q=p['valid']|single
emit('validity_only',x,q)
for i,t in enumerate(actors):
    y=x.copy()
    y[single,3]=t
    emit('replace'+str(i),y,q)
    if i==0:
        s=p['style'].copy();s[single,2]^=1
        emit('replace0_neg',y,q,style=s)
        s=p['style'].copy();s[single,1]=2-s[single,1]
        emit('replace0_voice',y,q,style=s)
        y[single,5]=0
        emit('replace0_no_verb',y,q)
save('intervention',changed=changed,actors=actors)
record('counterfactual',result)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
