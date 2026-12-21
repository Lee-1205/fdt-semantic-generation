"""V1821. Reconstruct the actual winning sense-word edge and enforce reading consistency"""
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
    assert free>82*2**30+512*2**20+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==14 and plan['solve_cap']==0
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
# No labelled input. A missing compatible edge must stay null.
prior=load(1790,'prior')
good=prior['good'];src=prior['src']
assert len(np.unique(good))==len(good) and np.array_equal(good[np.arange(len(good))^1],good^1)
geom=load(1794,'geometry0')
owner=geom['owner'];sense=geom['sense'][geom['pos']];words=geom['words']
assert np.array_equal(owner,geom['row'][geom['pos']]) and np.all(src[good[owner]]!=words)
quality=geom['specific'];assert np.isfinite(quality).all()
pred=load(1794,'decisions0')['full']
old=load(1794,'words0')['full']
assert np.all(pred[good]>=0)
n=len(pred);bound=np.searchsorted(owner,np.arange(len(good)+1))
assert np.all(np.diff(bound)>0) and np.all(np.diff(owner)>=0)
keys=np.arange(n)
def choose(h):
    scores=np.where(sense==h[good[owner]],quality,-np.inf)
    best=np.maximum.reduceat(scores,bound[:-1])
    j=np.minimum.reduceat(np.where((scores==best[owner])&np.isfinite(scores),np.arange(len(owner)),len(owner)),bound[:-1])
    take=j<len(owner)
    idx=np.full(n,-1,'i')
    idx[good[take]]=j[take]
    out=np.full(n,-1,'i')
    ok=idx>=0
    assert np.all(h[ok]==sense[idx[ok]]) and np.all(good[owner[idx[ok]]]==keys[ok])
    out[ok]=words[idx[ok]]
    tick()
    return out,idx
h=pred.copy()
other=h[keys^1]
alt,edge=choose(h)
swapped,peer=choose(other)
empty,_=choose(np.full_like(h,-1))
assert not (empty>=0).any()
assert np.array_equal(alt,choose(h)[0])
assert np.array_equal(alt[other==h],swapped[other==h])
compatible=np.logical_or.reduceat((words==old[good[owner]])&(sense==h[good[owner]]),bound[:-1])
# A surface can be linked to several readings. Reconstruct the winning EDGE,
# not just an existential edge for the winning word, before asserting parity.
row=geom['row']
first=np.searchsorted(row,np.arange(len(good)))
z=prior['add']
D=dict(prior)
def fold(x,r,b):
    y=x-(np.add.reduceat(x,b)/np.diff(np.r_[b,len(x)]))[r]
    return y/np.sqrt((np.add.reduceat(y**2,b)/np.diff(np.r_[b,len(x)]))[r]+1.e-7)
def arg(x,r,b):
    highest=np.maximum.reduceat(x,b)
    return np.minimum.reduceat(np.where(x==highest[r],np.arange(len(x)),len(x)),b)
def remap(name):
    z=D[name]
    score=z-np.maximum.reduceat(z,D['first'])[D['row']]
    R=dict(zip(zip(D['row'],D['h']),score))
    return np.array([R.get((k,t),-4.)for k,t in zip(row,geom["sense"])])

T=fold(geom['seed'],row,first)+fold(geom['split'],row,first)+fold(remap('add'),row,first)
assert np.array_equal(h[good],geom['sense'][arg(T,row,first)])
rank=fold(quality,owner,bound[:-1])+T[geom['pos']]
winning=arg(rank,owner,bound[:-1])
assert np.array_equal(old[good],words[winning])
same=(sense[winning]==h[good])
assert compatible[same].all()
assert np.array_equal(alt[good[same]],old[good[same]])
assert np.all((~compatible | (same | (np.diff(bound)>1))))
save('winner',idx=winning,aligned=same,compatible=compatible,sense=sense[winning],reading_score=T,combined=rank)
tick()
save('choice',sense=h,changed=other,alt=alt,edge=edge,swapped=swapped,swapped_edge=peer,old=old)
r=load(1528,'vectors')['residual']
out={}
for name,ix in [('locked',alt),('swap',swapped),('empty',empty)]:
    out[name]=np.where((ix>=0)[:,None],r[np.maximum(ix,0)],0)
    assert np.array_equal(out[name].any(1),ix>=0)
    tick()
save('channels',**out)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
