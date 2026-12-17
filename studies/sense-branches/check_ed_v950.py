"""V950. Frozen substitution distributions and projection through learned untagged topic communities."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from substitute_ed_v949b import unit,expand
A=Path('research/artifacts')
T=np.load(A/'ed_v915b_dec17/contrasts.npz')
z=np.load(A/'ed_v900_dec17/split.npz')
o=z['offsets'];x=z['ids'][o[32229]:]
test=T['index']+o[30894]-o[32229]
rows=np.unique(T['triples'])
ix=test[rows]
a,b,c=np.searchsorted(rows,T['triples']).T
w=x[ix];forms=w[a]
assert np.array_equal(forms,w[b])and np.array_equal(forms,w[c])
r=dict(np.load(A/'ed_v949c_dec17/responses.npz'))
g=dict(np.load(A/'ed_v949_dec17/stat.npz'))
b0=dict(np.load(A/'ed_v916_dec17/natural.npz'))
u,j=expand(r['ptr'],ix);ids=g['target'][r['col'][j]]
assert not np.any(w[u]==ids)
col=r['col'][j];v=r['prob'][j]
ptr=np.r_[0,np.bincount(u,minlength=len(ix)).cumsum()]
assert np.allclose(np.bincount(u,weights=v),1.)
def soft_margin(t):
    key=u*len(g['target'])+col
    assert (np.diff(key)>0).all()
    own,q=expand(ptr,a)
    def dot(other):
        tar=other[own]*len(g['target'])+col[q]
        pos=np.minimum(len(key)-1,np.searchsorted(key,tar))
        return np.bincount(own,weights=t[q]*t[pos]*(key[pos]==tar),minlength=len(a))
    return dot(b)-dot(c)
def margin(t):
    out=[]
    for l in range(0,len(a),512):
        j=slice(l,l+512)
        out.extend((t[a[j]]*(t[b[j]]-t[c[j]])).sum(1))
    return np.array(out)
h=b0['addr'][ids];valid=h>=0
raw=b0['bank']
def project(bank):
    mat=np.zeros((len(ix),raw.shape[1]),'f')
    for l in range(0,len(h),4096):
        sl=slice(l,l+4096)
        np.add.at(mat,u[sl],bank[h[sl]]*(v[sl]*valid[sl])[:,None])
    return unit(mat)
guard()
proj=project(raw)
m=np.load(A/'ed_v946c_dec17/margins.npz')
q=np.load(A/'ed_v948_dec17/margins.npz')
d={k:m[k]for k in ('kc','continuous_128_normal','post','with_prior','no_prior')}
d['sub']=soft_margin(np.sqrt(v))
d['project']=margin(proj)
d['kc_sub']=d['kc']+d['sub']
d['kc_project']=d['kc']+d['project']
d['kc_sub_project']=d['kc']+.5*d['sub']+.5*d['project']
d['early']=m['mixed']
nulls=[]
rg=np.random.default_rng(950)
# Permute only within frequency bands to preserve sparsity and cue coverage.
partition=np.floor(np.log2(g['frequency'][b0['word']])).astype(int)
for i in range(12):
    guard()
    perm=np.arange(len(raw))
    for k in np.unique(partition):
        band=np.flatnonzero(partition==k)
        perm[band]=rg.permutation(band)
    nulls.append(margin(project(raw[perm])))
def win(s):return np.where(abs(s)<=1.e-6,.5,(s>0).astype(float))
def score(mask):
    words,idx,cnt=np.unique(forms[mask],return_inverse=True,return_counts=True)
    n=len(words)
    def avg(t):return np.bincount(idx.flatten(),weights=win(t[mask]))/cnt
    tab={k:avg(t)for k,t in d.items()}
    tab['null']=np.mean([avg(v0)for v0 in nulls],0)
    tab['kc_null']=np.mean([avg(v0+d['kc'])for v0 in nulls],0)
    boot=np.random.default_rng(950).integers(n,size=(3000,n))
    ci={}
    for k,l in [('project','null'),('kc_project','kc_null'),('kc_sub','kc'),('kc_sub_project','kc'),('sub','kc'),('kc_sub_project','continuous_128_normal')]:
        a0=tab[k]-tab[l]
        ci[k+'-'+l]=[float(a0.mean()),*np.quantile(a0[boot].mean(1),[.025,.975]).tolist()]
    return dict(n=int(mask.sum()),words=n,macro={k:float(t.mean())for k,t in tab.items()},micro={k:float(win(t[mask]).mean())for k,t in d.items()},
        ties={k:int((abs(t[mask])<=1.e-6).sum())for k,t in d.items()},ci=ci)
stats={}
for k,mask in dict(all=m['all'],held=m['held'],no_shared=q['no_shared_cue'],trained=m['supervised']).items():
    guard();stats[k]=score(mask)
with (root/'metrics.json').open('x')as f:json.dump(dict(stats=stats,usable=int((proj.sum(1)>0).sum()),mass=float(v[valid].sum()/len(ix))),f)
with (root/'margins.npz').open('xb')as f:np.savez(f,**d,nulls=np.asarray(nulls))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
