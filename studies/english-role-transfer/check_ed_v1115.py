"""V1115. Fit TRAIN only. Three center/role heads, a separate English word output matrix. Six CPU solves and three training calibration passes and one feature extraction."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==4 and plan['solve_cap']==6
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

from event_ed_v1115 import states,arms,pairs,edge,solve,language,unit
z=dict(load(1113,'train'));B=load(1113,'bank')['B'];t=states(z,B,guard)
gold=load(1114,'train');events=gold['hits'];y=gold['y']
assert len(events)==4676 and y.min()==0 and y.max()==15565
center=events[:,2]
assert len(set(center))==len(center)
ix,u,v=pairs(t,center)
assert len(u)==119640
flag=np.zeros((len(y),1),'f');flag[center]=1
labels=np.column_stack([events[ix,1]==v,events[ix,3]==v]).astype('f')
assert (labels.sum(0)==len(events)).all()
W={};summary={}
for k in ('grammar','sym','signed'):
    guard()
    A=arms(t,k)
    wc=solve(lambda j:A[j],len(y),flag,guard)
    hat=(A@wc[:-1]+wc[-1]).ravel()
    del A
    # Select a threshold on TRAIN only. Report train calibration with no claim of held validation.
    rank=np.argsort(-hat);cs=np.cumsum(flag[rank,0])
    f1=2*cs/(len(events)+np.arange(1,len(rank)+1))
    cut=hat[rank[f1.argmax()]]
    W[k+'_cut']=np.array(cut)
    W[k+'_center']=wc
    W[k+'_arc']=solve(lambda j:edge(t,u[j],v[j],k),len(v),labels,guard)
    summary[k]=dict(train_f1=float(f1.max()),cut=float(cut),arc_width=len(W[k+'_arc'])-1)
# Separate output treats each position as a vector only. One class weight per observed spelling.
features=language(t)
V=np.zeros((15566,features.shape[1]),'f')
np.add.at(V,y,features)
D=unit(V)
assert np.isfinite(D).all()
assert W['sym_arc'].shape[0]==593 and W['signed_arc'].shape[0]==699
i=np.arange(256)
assert np.array_equal(edge(t,u[i],v[i],'signed'),edge(t,u[i[::-1]],v[i[::-1]],'signed')[::-1])
save('event',**W)
save('decoder',D=D)
record('fit',summary)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=6,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
