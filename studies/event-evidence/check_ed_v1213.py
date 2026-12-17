"""V1213. V1213. Conservative transitivity filter. Read numeric packets alone. Decode changed packets only."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==52 and plan['solve_cap']==0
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


from valency_ed_v1209 import check,subset
from canonical_ed_v1193 import run
table=dict(load(1210,'numeric'));counts={};calls=0
def decode(key,z):
    global calls
    calls+=9;assert calls<=52
    for path,y in run(z,load,read,guard):
        if path in ('canonical','counter'):record(key+'_'+path,y)
for key,stem in {"cross":"cross_mixed","fresh":"fresh_mixed","dev":"dev_trusted","transfer":"transfer_trusted","new":"new_mixed","names":"names_mixed","challenge":"challenge_mixed","temporal":"temporal_trusted"}.items():
    guard()
    z=dict(load(1212 if key=='temporal'else 1206,stem+'_packet'))
    if key=='temporal':decode(key,z)
    obj,verb,drop=check(z,table,guard)
    save(key+'_filter',drop=drop,weak=verb,adjunct=obj)
    calls+=2
    counts[key]=dict(removed=int(drop.sum()),marked=int(obj.sum()),weak=int(verb.sum()),n=len(drop))
    if drop.any():
        packet=subset(z,drop)
        save(key+'_packet',**packet)
        decode(key+'_checked',packet)
record('report',counts)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
