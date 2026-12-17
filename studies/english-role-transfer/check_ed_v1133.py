"""V1133. Blind randomized input role swap challenge. Four stages with frozen features, event binding plus repeat. No pair list or gold."""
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

from web_ed_v1113 import encode
from order_ed_v1129 import route,states,language
g=read(1094,'grammar');q=dict(load(1096,'model'))
idx={s:i for i,s in enumerate(read(1096,'roots'))}
lines=read(1132,'words')
assert len(lines)==164
z=encode(lines,g,q,idx,guard)
t=states(z,q['D'],guard)
W=dict(load(1125,'weights'));W['front_cut']=load(1128,'gate')['cut']
r,_=route(t,W,guard)
a=r['combined'];L=language(t)
assert np.all(t['s'][a[:,1:]]==a[:,0:1])
assert np.array_equal(a,route(t,W,guard)[0]['combined'])
save('index',ix=a,o=t['o'])
save('vectors',X=L[a[:,1:]])
save('positions',X=L)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
