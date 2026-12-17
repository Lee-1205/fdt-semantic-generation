"""V1123. Fixed English outputs on separate document panel before scoring. Twenty batched readout passes plus one development channel control. Never read gold."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==21 and plan['solve_cap']==0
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

from spelling_ed_v1120 import classify
D=load(1115,'decoder')['D']
U=dict(load(1119,'split'));q=read(1119,'spell');H=dict(load(1119,'lemma'))
rules=(q['lemmas'],{(j,w):(d,a)for j,w,d,a,n,m in q['edits']})
# Four orthogonal heads: previous, split, zero C at realization only, and spelling.
def route(X):
    vals=X.reshape(-1,337)
    def top(v,d):
        a=[]
        for j in range(0,len(v),384):
            guard()
            scores=v[j:j+384]@d.T
            assert np.isfinite(scores).all()
            a.append(scores.argmax(1))
        return np.concatenate(a).reshape(X.shape[:-1])
    split,spell=classify(X,U,H,rules,guard)
    return dict(single=top(vals,D),conditional=split,spelling=spell,
                zeroC=U['y'][top(vals[:,:241],U['D'][:,:241])])
for k in ('positions','signed'):
    Z=load(1122,k);assert Z.files==['X']
    X=Z['X'];out=route(X)
    if k=='signed':
        check=route(X[:,[2,1,0]])
        assert all(np.array_equal(out[key][:,[2,1,0]],check[key])for key in out)
        for key,p,b in [('zeroP',0,192),('zeroG',192,241)]:
            z=X.copy();z[:,:,p:b]=0
            out[key]=route(z)['conditional']
    save(k,**out)
# Additional dev position control is kept separate. No evaluation indices.
z=load(1116,'positions')['X']
a=[]
for i in range(0,len(z),384):
    guard();a.append(U['y'][(z[i:i+384,:241]@U['D'][:,:241].T).argmax(1)])
save('dev_control',zeroC=np.concatenate(a))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=21,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
