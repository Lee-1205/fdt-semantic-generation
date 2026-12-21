"""V1589. Freeze natural training noun prototypes for output transfer."""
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
    assert free>102*2**30+512*2**20+48*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==95 and plan['solve_cap']==0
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

# Semantic prototypes are summaries of earlier training sites in each noun reading.
# Natural examples only. No held glosses or output packets enter fitting.
from read_ed_v1102 import unit
from separate_ed_v1585 import surround,project
from signed_ed_v1107 import features,neighbours
def train():
    z=dict(load(1100,'fit'))
    b=load(1354,'boundaries');o=b['o']
    B=load(1113,'bank')['B'];m=dict(load(1585,'metric'))
    a=load(1576,'partition');p=a['positions'];target=a['training']
    assert np.array_equal(b['doc'][np.searchsorted(o,p,side='right')-1],a['doc'])
    s=neighbours(z['mark'],o)
    assert len(p)==39028 and len(np.unique(p))==len(p)
    X=np.empty((len(p),594),'f')
    for i in range(0,len(p),512):
        tick()
        X[i:i+512]=features(z,o,s,p[i:i+512],B)
    V=surround(z,o,p,B,guard)
    a=project(X,V,m);tick()
    h=load(1571,'audit')['h']
    _,tie=np.unique(h,return_inverse=True);tie=tie.ravel()
    cnt=np.bincount(target,minlength=len(h))
    out=dict(count=cnt)
    for name,U in [('kc',X[:,201:297]),('neighbor',V),('pooled',unit(V[:,:96]+V[:,96:])),('sides',a['sides']),('wrong',a['wrong'])]:
        tick()
        mu=U.mean(0)
        sums=np.zeros((len(h),U.shape[1]),'f')
        val=unit(U-mu);val[~U.any(1)]=0
        np.add.at(sums,tie[target],val)
        out[name]=unit(sums)[tie]
        out[name+'_center']=mu
    save('prototype',**out)
    record('policy',dict(n=len(p),train_support=int((cnt>0).sum()),criterion='Compare neighbor to kc, pooled, rotated neighbor, and mixed training frequency. Both natural and authored, both full and alternate-only. Keep V1574 scoring scale of half log(1+mass) plus six times cosine, no fitting to development. Report both-correct, total and interventions.'))
train()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
