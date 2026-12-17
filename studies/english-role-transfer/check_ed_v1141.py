"""V1141. Fill only missing content at previously predicted sites. Preserve every old value and compare a rotation of recovered memberships. No labels."""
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

from pool_ed_v1139 import family,norm
g=read(1094,'grammar');keys=read(1140,'keys')
idx={w:i for i,w in enumerate(keys)}
b=dict(load(1140,'pool'));basis=load(1113,'bank')['B']
P=norm(np.einsum('ij,ijk->ik',b['weight'],basis[b['index']]))
assert np.allclose(P,b['P'],atol=1.e-6) and len(P)==174
for name in ('dev','transfer','swap'):
    guard()
    if name=='swap':
        words=read(1132,'words');ix=load(1133,'index')['ix'][:,1:]
        X=load(1133,'vectors')['X'];Y=load(1133,'positions')['X'];tags=Y[:,192:241].argmax(1)
        assert np.array_equal(X,Y[ix])
    else:
        words=read(1093,'dev_words')if name=='dev'else read(1121,'words')
        z=dict(load(1113,'dev')if name=='dev'else load(1121,'held'))
        tags=z['g'];ix=load(1129,name+'_role')['combined'][:,1:]
        X=load(1129,name+'_output')['combined']
    assert np.array_equal(X[:,:,192:241].argmax(2),tags[ix])
    roots=family(words,tags,g,guard)
    ids=np.asarray([idx.get(w,-1)for w in roots])[ix]
    missing=np.linalg.norm(X[:,:,:192],axis=2)<1.e-6
    add=(ids>=0)&missing
    assert (missing[ids>=0]).all()
    new=X.copy()
    new[:,:,:192][add]=P[ids[add]]
    assert np.array_equal(new[:,:,192:],X[:,:,192:])and np.array_equal(new[~add],X[~add])
    # Circulate the new content over the fixed bank. No label information.
    shuffled=X.copy()
    shuffled[:,:,:192][add]=P[(ids[add]+37)%len(P)]
    assert ((shuffled[:,:,:192][add]*new[:,:,:192][add]).sum(1)<.99999).all()
    save(name,normal=new,shuffled=shuffled,add=add)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=6,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
