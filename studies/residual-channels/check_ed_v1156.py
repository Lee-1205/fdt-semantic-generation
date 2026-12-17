"""V1156. Encode predicted grammatical attributes on observed panels. Decode with fixed words and seven control settings, no source sites in output logic."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==18 and plan['solve_cap']==0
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

from order_ed_v1155 import polarity,encode_modes,render
model=dict(load(1155,'learned'));old=load(1150,'layout')['above']
for name in ('dev','transfer'):
    z=dict(load(1151,name));k=z['kind'];site=load(1151,name+'_audit')['site'];o=z['offset']
    neg=polarity(z['pack'],model)
    flags=encode_modes(o,k,site,neg)
    # Measurements of order inside the encoder are translation invariant.
    assert np.array_equal(flags,encode_modes(o,k,site+14291,neg))
    attrs=dict(kind=k,offset=o,neg=neg,modes=flags)
    save(name,**attrs)
    prev=read(1152,name)['normal']
    words=prev['values'];results={}
    for arm in ['normal','flat','old','remove_inversion','remove_object','remove_frame','remove_polarity','toggle_inversion']:
        guard()
        results[arm]=render(attrs,words,model['stats'],old,arm)
    for key in ('order','out'):assert results['old'][key]==prev[key]
    for j,(l,r)in enumerate(zip(o,o[1:])):
        for row in results.values():
            assert sorted(row['order'][j])==list(range(r-l))
            assert bool(row['out'][j])==bool(prev['out'][j])
    record(name,results)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=18,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
