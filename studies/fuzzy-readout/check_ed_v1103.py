"""V1103. Blind read of all 153559 positions, three controls and three baselines plus joint reread. No text or development labels."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==0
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

from read_ed_v1102 import embed,inputs
z=dict(load(1100,'dev'))
assert set(z)=={'mark','p','pw','c','cw'}
r=dict(load(1102,'probe'));B=r['bank']
rng=np.random.default_rng(1103)
n=len(z['mark']);assert n==153559
# Rotate context only among identical Kp+form patterns, with no gold info.
finger=np.column_stack([z['p'],z['pw'].view(np.int16),z['mark']]).astype('<i2')
s=finger.view('V'+str(finger.shape[1]*2)).reshape(-1)
order=np.lexsort((rng.random(n),s))
uniq=np.r_[0,1+np.flatnonzero(s[order[1:]]!=s[order[:-1]]),n]
swap=np.empty(n,'i');swap[order]=np.roll(order,1)
swap[order[uniq[:-1]]]=order[uniq[1:]-1]
assert np.array_equal(s[swap],s)and np.array_equal(np.sort(swap),np.arange(n))
base=np.arange(n);batch=1024
labels=['form','prior','joint','swap','drop1','scramble_p','no_p']
out={k:np.empty(n,'i2')for k in labels}
out.update(swap_index=swap,majority=np.full(n,r['freq'].argmax(),'i2'))
perm=rng.permutation(1024)
permz=dict(z,p=perm[z['p']].astype('i2'))
def group(u):
    g,p,c=embed(z,u,u,B)
    _,_,cc=embed(z,u,swap[u],B)
    _,pd,_=embed(z,u,u,B,True)
    _,pp,_=embed(permz,u,u,B)
    assert np.array_equal(c[swap[u]==u],cc[swap[u]==u])
    joint=inputs(g,p,c)
    choices=[joint[:,:9],joint[:,:201],joint,inputs(g,p,cc),inputs(g,pd,c),inputs(g,pp,c),inputs(g,np.zeros_like(p),c)]
    for name,f in zip(labels,choices,strict=True):
        wt=name if name in ('prior','form') else 'joint'
        logits=f@r[wt]+r[wt+'_b']
        assert np.isfinite(logits).all()
        yield name,logits.argmax(1)
for i in range(0,n,batch):
    guard()
    u=base[i:i+batch]
    for name,pred in group(u):out[name][u]=pred
# Repeat the complete route on one batch. Read-only feature ablations above.
g,p,c=embed(z,base[:batch],base[:batch],B)
assert np.array_equal((inputs(g,p,c)@r['joint']+r['joint_b']).argmax(1),out['joint'][:batch])
assert np.array_equal(out['joint'][swap==base],out['swap'][swap==base])
save('pred',**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=8,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
