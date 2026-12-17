"""V1006. Frozen conditional predictions before decoding; no test labels."""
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


from contexts_ed_v998 import local,vote
from field_ed_v1005 import combine
A=Path('research/artifacts')
t=dict(np.load(A/'ed_v998_dec17/memory2489.npz'))
extra=dict(np.load(A/'ed_v1005_dec17/domain.npz'))
for name,code in [('test',994),('fresh',1003),('new',973)]:
    q=dict(np.load(A/('ed_v%d_dec17/scoped.npz'%code)))
    o,x,h=q['o'],q['x'],q['key'];ptr=q['ptr']
    z=np.load(A/('ed_v%d_dec17/scores.npz'%code if code!=973 else 'ed_v983_dec17/new.npz'))
    ctx=local(x,o,np.arange(len(x)),t['lex'],t['w'],guard)
    out={'prior':z['with_prior']}
    for k in ['fit0','fit8','bad8']:
        out[k]=vote(ctx,ptr,h,out['prior'],t[k],t['count'+k[-1]],guard)
    if name!='fresh':
        assert np.array_equal(out['fit8'],np.load(A/('ed_v999_dec17/'+name+'.npz'))['2489_fit8'])
    for mode in ['normal','size','no_rare','rotate','centered']:
        k=mode if mode not in ('rotate','centered')else 'normal'
        key=extra[k+'_key']
        if mode=='rotate':key=np.roll(key,1,1)
        if mode=='centered':key=key-key.mean(1,keepdims=True)
        out[mode]=combine(x,o,ptr,h,out['fit8'],extra[k+'_emb'],key,guard)
    own=np.repeat(np.arange(len(x)),np.diff(ptr))
    assert all(np.isfinite(y).all()and np.allclose(np.bincount(own,weights=y,minlength=len(x)),np.diff(ptr)>0,atol=2e-6)for y in out.values())
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
