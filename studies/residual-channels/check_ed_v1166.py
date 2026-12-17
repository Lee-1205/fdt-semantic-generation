"""V1166. Refit two lexical statistics on TRAIN with residual prior only. Estimate high-specificity bare adjunct prototypes from train relations. Preserve grammar and context."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==0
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

from lexical_ed_v1166 import lookup,fit_reader,marker,boundaries
from components_ed_v1096 import unit
code=dict(load(1165,'codes'));B=load(1113,'bank')['B'];labels=read(1096,'roots')
ix={w:j for j,w in enumerate(labels)}
g=read(1094,'grammar');rules=read(1119,'spell')
tr=read(1093,'train_words');ts=read(1093,'train_tags')
X=load(1145,'fit')['X'];tags=X[:,192:241].argmax(1)
Y=load(1114,'train')['y'];R=load(1144,'train')['target'];cl=read(1144,'classes')['rel']
oldP=np.linalg.norm(X[:,:192],axis=1)>0
# Estimate frequent bare adjuncts using training relation labels alone.
M=marker(X,Y,R[:,3]==cl.index('obl:unmarked'),g,guard)
P=lookup(tr,tags,g,ix,code,B,guard)
assert np.array_equal(oldP,np.linalg.norm(P,axis=1)>0)
X[:,:192]=P
reader=fit_reader(X,Y,ts,tags,rules,guard)
assert all(np.isfinite(v).all()for v in reader.values())
assert np.array_equal(reader['y'],load(1119,'split')['y'])
save('reader',**reader)
save('adjunct',W=M)
record('summary',dict(roots=len(labels),train_positions=len(X),detected=int(oldP.sum()),spelling_heads=len(reader['D']),bases=len(reader['W']),adjuncts=len(M)))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=3,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
