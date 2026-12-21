"""V1752. Build train-only numerical context observations and separate supervision"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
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
    assert free>82*2**30+512*2**20+40*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==220 and plan['solve_cap']==0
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
from context_verb_ed_v1752 import features,key,addresses
meta=read(942,'translation');vocab=read(1096,'roots')
idx={v:k for k,v in enumerate(vocab)}
allowed={(idx[w.split('%')[0]],v[0])for w,v in meta.items() if '%2:' in w and w.split('%')[0]in idx}
train=load(1087,'train');src=train['src']==0
u=train['at'][src];h=train['h'][src]
assert len(u)==88286 and (u[1:]>u[:-1]).all()
B=load(1113,'bank')['B'];M=load(1528,'vectors')
t=dict(p=M['membership'],pw=M['weight'])
z=dict(load(1100,'fit'));b=dict(load(1354,'boundaries'))
r=addresses(z,t,tick)[u]
keep=np.array([(v,i)in allowed for v,i in zip(r,h)])
sites=u[keep];f=r[keep];h=h[keep]
assert len(sites)==37471
pairs,goal=np.unique(np.column_stack([f,h]),axis=0,return_inverse=True)
goal=goal.ravel()
k,freq=np.unique(pairs[:,0],return_counts=True)
o=np.r_[0,freq.cumsum()]
assert len(k)==1935 and len(pairs)==4526
doc=b['doc'][np.searchsorted(b['o'],sites,side='right')-1]
X=features(z,b['o'],sites,B,tick)
group=np.searchsorted(k,f)
assert np.all((goal>=o[group])&(goal<o[group+1]))
save('bank',p=t['p'][k],pw=t['pw'][k],o=o)
save('observations',X=X.astype('f2'),group=group,doc=doc)
save('answers',goal=goal)
save('scoring',f=pairs[:,0],h=pairs[:,1],sites=sites)
record('protocol',dict(rows=len(X),verbs=len(k),readings=len(pairs),n_doc=len(set(doc)),features=['KC96','left96','right96','mark70']))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
