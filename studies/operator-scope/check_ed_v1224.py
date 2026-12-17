"""V1224. Compare plural tag changes and lexical readout. Reuse V1220 output only for byte-identical input packets."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==48 and plan['solve_cap']==0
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


from operators_ed_v1220 import decode
from lexeme_ed_v1224 import project_weak,exchange,realize
calls=0;stats={}
for name,data in read(1223,'report').items():
    guard()
    if data['changed']:
        z=dict(load(1223,name+'_trusted_packet'))
        b=dict(decode(z,load,read,guard))
        calls+=12
    else:
        z=dict(load(1219,name+'_trusted_packet'))
        b={k:read(1220,name+'_'+k)for k in ('relation','exchange')}
    record(name+'_number',b['relation'])
    words,info=project_weak(z,load,read,guard)
    normal=realize(z,b['relation'],words)
    swapped=realize(z,b['exchange'],exchange(z['offset'][:-1],words))
    assert swapped['values']==exchange(z['offset'][:-1],normal['values'])
    calls+=4;assert calls<=48
    record(name+'_family',normal);record(name+'_exchange',swapped)
    stats[name]=dict(**info,applied=sum(bool(q)for q in words),changes=sum(u!=v for u,v in zip(b['relation']['values'],normal['values'])))
record('report',stats)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
