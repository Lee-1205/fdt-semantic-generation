"""V1129. One independent fronting threshold. Same two panels and unchanged weights. Four state and four route passes including prefix checks."""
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

from order_ed_v1129 import route,states,language
W=dict(load(1125,'weights'));B=load(1113,'bank')['B'];W['front_cut']=load(1128,'gate')['cut']
for panel in ['dev','transfer']:
    z=dict(load(1113,'dev')if panel=='dev'else load(1121,'held'))
    t=states(z,B,guard)
    q,modes=route(t,W,guard)
    L=language(t)
    for k,h in q.items():
        assert np.all(t['s'][h[:,1:]]==h[:,0:1])and len(h)==len(set(h[:,2]))
    end=90;stop=z['o'][end]
    sub={k:v[:end+1]if k=='o'else v[:stop]for k,v in z.items()}
    check,_=route(states(sub,B,guard),W,guard)
    for k,h in q.items():assert np.array_equal(h[h[:,0]<end],check[k])
    save(panel+'_role',**q,modes=modes)
    save(panel+'_output',**{k:L[h[:,1:]]for k,h in q.items()})


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=8,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
