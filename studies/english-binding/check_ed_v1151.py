"""V1151. Two predicted dependency panels, two independent boundary checks. Exclude text, source positions and evaluation annotations from modifier packets."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==4 and plan['solve_cap']==0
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

from packet_ed_v1150 import packets
from read_ed_v1102 import unit
d=Path('runs/ed_v1146_dec17')
assert sha(d/'tree.npz')=='3cb49da9c0b5ea44fc47198b9b04bed9eb113637692f8026bec07fecf5352039'
pred=dict(np.load(d/'tree.npz',allow_pickle=False));classes=read(1144,'classes')['rel']
aliases=read(1150,'aliases')
lookup={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as f:
    B=f['D'];ids={ (w,t):lookup[a]for w,t,a,n in aliases}
    soft=f['soft'][list(ids.values())]
ix=np.argpartition(-soft,23,axis=1)[:,:24];ix.sort(axis=1)
mass=np.take_along_axis(soft,ix,axis=1).astype('f2').astype('f')
vectors=unit(np.einsum('ij,ijk->ik',mass,B[ix]))
key={k:v for k,v in zip(ids.keys(),vectors,strict=True)}
for name in ['dev','transfer']:
    guard()
    z=dict(load(1145,name));X=z['X'];o=z['o']
    extra=load(1145,name+'_extra')['p']
    words=read(1093,'dev_words')if name=='dev'else read(1121,'words')
    W=[w.lower()for s in words for w in s]
    tags=X[:,192:241].argmax(1)
    h=load(1148,name)['tree_normal']
    parent=pred[name+'_normal_parent'];rel=pred[name+'_normal_rel']
    off,kind,site=packets(h,o,parent,rel,classes)
    assert np.array_equal(site[off[:-1,None]+np.arange(3)],h[:,1:])
    # Assert that adding a sentence elsewhere cannot attach an argument across the boundary.
    mid=len(words)//2;left=h[h[:,0]<mid];end=o[mid]
    cut,k,v=packets(left,o[:mid+1],parent[:end],rel[:end],classes)
    assert np.array_equal(k,kind[:len(k)])and np.array_equal(v,site[:len(v)])and np.array_equal(cut,off[:len(cut)])
    # No input positions or text in the packet. Keys are resolved upstream.
    updated=X[site].copy()
    empty=(np.linalg.norm(updated[:,:192],axis=1)==0)&(np.linalg.norm(extra[site],axis=1)==0)
    change=np.zeros(len(kind),bool)
    for j in np.flatnonzero(empty):
        i=site[j];a=key.get((W[i],tags[i]))
        if a is not None:
            updated[j,:192]=a;change[j]=True
    assert not change[kind<3].any() or np.all(empty[change])
    save(name,pack=updated,backup=extra[site],offset=off,kind=kind)
    save(name+'_control',original=X[site],change=change)
    save(name+'_audit',site=site)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
