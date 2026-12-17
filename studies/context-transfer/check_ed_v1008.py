"""V1008. Audit group equality and transfer a purely numerical packet to an isolated English parent-word decoder."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from carrier_ed_v1008 import carrier,xfer
from collections import Counter
A=Path('research/artifacts')
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
fit=np.load(A/'ed_v998_dec17/memory2489.npz')['fit8']
def code(h):
    p=slice(*g['offset'][h:h+2])
    return hashlib.sha256(g['group'][p].tobytes()+g['mass'][p].tobytes()).digest()
keys=[code(i)for i in range(70184)]
nonempty=np.diff(g['offset'])>0
def split(values):
    c=Counter(values)
    return dict(n=len(values),distinct=len(c),collided=sum(n for n in c.values()if n>1),largest=max(c.values()))
grp,usage=carrier(g,fit,guard)
full=[(k,hashlib.sha256(u.tobytes()).digest())for k,u in zip(keys,usage)]
def stats(values):
    ans=split([v for v,ok in zip(values,nonempty)if ok])
    words=0;amb=0
    for i in np.flatnonzero(np.diff(g['ext'])>1):
        sub=[values[j]for j in g['more'][slice(*g['ext'][i:i+2])]if nonempty[j]]
        if len(sub)>1:
            words+=1;amb+=int(len(set(sub))<len(sub))
    return dict(nonempty=ans,poly_forms=words,at_least_one_collision=amb)
s1,s2=58228,58233
assert keys[s1]==keys[s2]and np.array_equal(grp[s1],grp[s2])and full[s1]!=full[s2]
report=dict(group=stats(keys),augmented=stats(full),example_cos=float(usage[s1]@usage[s2]),slots=int(np.diff(g['offset'])[s1]),empty=int((~nonempty).sum()))
with (root/'basis.npz').open('xb')as f:np.savez(f,graph=grp,usage=usage)
with (root/'audit.json').open('x')as f:json.dump(report,f)
for name,code0 in [('test',994),('fresh',1003),('new',973)]:
    q=dict(np.load(A/('ed_v%d_dec17/scoped.npz'%code0)))
    pred=np.load(A/('ed_v1006_dec17/'+name+'.npz'))
    slots={}
    for mode in ['normal','fit8','prior','rotate']:
        slots[mode]=xfer(grp,usage,q['key'],q['ptr'],pred[mode],guard)
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,**slots)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
