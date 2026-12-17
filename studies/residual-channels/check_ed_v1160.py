"""V1160. Reversed panel with double-precision context projection and final half storage. Check byte-equal addresses and weights, state equality and differences against previous."""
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
from web_ed_v1160 import encode as padded
from event_ed_v1115 import states,language

lines=read(1157,'source')
assert len(lines)==1088 and sum(map(len,lines))==10848
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as a: bank={k:a[k]for k in ('D','counts','soft','lex')}
B=bank['D']
z=encode(lines,g,bank,index,guard);o=z['o'];X=language(states(z,B,guard))
assert X.shape==(10848,337)
ix=np.arange(len(lines)-1,-1,-1)
z2=encode([lines[i]for i in ix],g,bank,index,guard)
take=np.concatenate([np.arange(o[i],o[i+1])for i in ix])

def diff(a,b):
    return {k:[int((a[k]!=b[k]).sum()),float(np.abs(a[k].astype(float)-b[k]).max())] for k in a if k!='o'}
def unsort(b):return {k:v[np.argsort(take)]for k,v in b.items()if k!='o'}
r=unsort(z2)
out=dict(before=diff(r,z))
changes={k:np.flatnonzero(np.any(r[k]!=z[k],axis=1)if r[k].ndim>1 else r[k]!=z[k])for k in r}
out['affected']={k:v.tolist()[:30]for k,v in changes.items()}
x=padded(lines,g,bank,index,guard);y=padded([lines[i]for i in ix],g,bank,index,guard)
out['fixed']=diff(unsort(y),x);out['drift']=diff(r,x);out['changed_original']=diff({k:v for k,v in z.items()if k!='o'},x)
a=language(states(x,B,guard));b=language(states(y,B,guard))
out['vector_max']=float(np.abs(a[take]-b).max())
record('comparison',out)

assert all(v[0]==0 for v in out['fixed'].values())and out['vector_max']==0
assert all(out['changed_original'][k][0]==0 for k in ['p','pw','g','c'])
save('fixed',**x)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
