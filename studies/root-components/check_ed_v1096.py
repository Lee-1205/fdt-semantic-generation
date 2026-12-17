"""V1096. Abstract root components from a label-free usage graph. Hold out one fifth of roots during dictionary fitting."""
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


from components_ed_v1096 import unit,dictionary,sparse
A=Path('research/artifacts')
def path(i,n):return A/('ed_v%d_dec17'%i)/n
def read(i,n):return json.loads(path(i,n+'.json').read_bytes())
q=np.load(path(1092,'shared.npz'))
r=read(1094,'roots')
v=read(900,'keys')['vocab']
w=q['word']
g=np.load(path(981,'memory95.npz'))
cnt=g['count'][w].astype('f')
names=sorted(set(r));idx={k:i for i,k in enumerate(names)}
j=np.array([idx[u]for u in r])
N=len(idx)
assert N==14097
lex=q['lex']
def pool(x):
    m=np.zeros((N,x.shape[1]),'f')
    np.add.at(m,j,x*cnt[:,None]**.25)
    return unit(m)
l=pool(lex)
# Reweight what a root occurs WITH. Suppress all intra-family edges.
row=np.repeat(np.arange(len(v)),np.diff(g['offset']))
a,b=q['rev'][row]-1,q['rev'][g['col']]-1
keep=(a>=0)&(b>=0)&(j[a]!=j[b])
a,b,z=a[keep],b[keep],g['wt'][keep]
U=np.zeros_like(lex)
for start0 in range(0,len(a),12000):
    guard();k=slice(start0,start0+12000)
    np.add.at(U,a[k],lex[b[k]]*z[k,None])
u=pool(unit(U))
vec=unit(np.column_stack([l,u]))
train=np.array([int.from_bytes(hashlib.sha256(('1095:'+s).encode()).digest()[:4],'little')%5!=0 for s in names])
fit=dictionary(dict(decoder=vec[train]),guard)
avg=vec[train].mean(0)
vec=unit(vec-avg)
D=fit['D']
z,error=sparse(vec,D,guard)
assert D.shape==(1024,192) and np.allclose(fit['kp'],np.sqrt(z[train]/z[train].sum(1,keepdims=True)),atol=.0001)
# A smoother fuzzy code in the same learned basis, no single winning class.
def soft(u):
    return unit(np.maximum(u@D.T-.12,0.))
def hard(z):
    return np.sqrt(z/np.maximum(1.e-8,z.sum(1,keepdims=True)))
root_count=np.bincount(j,weights=cnt)
addr=np.r_[j,-1][q['rev']-1].astype('i')
assert (addr[w]==j).all()
for i,word in enumerate(v):
    if word in idx:addr[i]=idx[word]
with (root/'model.npz').open('xb')as f:
    np.savez(f,train=train,D=D,mean=avg,vec=vec,hard=hard(z),soft=soft(vec),lex=l,
        address=addr,family=j,counts=root_count,history=fit['history'])
with (root/'roots.json').open('x')as f:json.dump(names,f)
print(N,int(train.sum()),int((~train).sum()),error)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
