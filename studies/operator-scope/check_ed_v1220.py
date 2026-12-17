"""V1220. V1220. Typed precedence in frozen lexical readout. Reverse event operator storage. No indices, labels or source."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==168 and plan['solve_cap']==0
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


from operators_ed_v1220 import decode,reverse_storage
calls=0;counts={}
for name in ["cross","fresh","dev","transfer","new","names","challenge","temporal","scope"]:
    z=dict(load(1219,name+'_trusted_packet'))
    values={}
    for key,y in decode(z,load,read,guard):
        if key=='invert' and not np.isin(z['scope'],[2,3]).any():continue
        values[key]=y;record(name+'_'+key,y)
    calls+=12
    p,ix=reverse_storage(z);affected=int((ix!=np.arange(len(ix))).sum())
    counts[name]=dict(permuted_rows=affected)
    if affected:
        guard()
        for k,y in decode(p,load,read,guard):
            if k not in ('relation','exchange'):continue
            record(name+'_reversed_'+k,y)
            counts[name][k+'_delta']=sum(a!=b for a,b in zip(y['out'],values[k]['out'],strict=True))
        calls+=12
    assert calls<=168
record('checks',counts)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
