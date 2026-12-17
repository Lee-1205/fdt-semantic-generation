"""V999. Inference on all available candidates, every position, no test labels."""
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
A=Path('research/artifacts')
for name,code in [('test',994),('new',973),('corpus',945)]:
    if code==945:
        q=dict(np.load(A/'ed_v945_dec17/predictions.npz'))
        d=np.load(A/'ed_v900_dec17/split.npz')
        o=d['offsets'];x=d['ids'][o[32229]:];o=o[32229:]-o[32229]
        h=q['address']
    else:
        q=dict(np.load(A/('ed_v%d_dec17/scoped.npz'%code)))
        o,x,h=q['o'],q['x'],q['key']
    ptr=q['ptr']
    z=np.load(A/('ed_v994_dec17/scores.npz' if name=='test' else 'ed_v983_dec17/'+name+'.npz'))
    out={k:z[k]for k in ['local','all','expanded','with_prior']}
    for j in [0,256,2489]:
        guard()
        t=dict(np.load(A/('ed_v998_dec17/memory%d.npz'%j)))
        ctx=local(x,o,np.arange(len(x)),t['lex'],t['w'],guard)
        for k in (['fit0'] if name=='corpus' else ['fit0','fit2','fit8','bad8']):
            out[str(j)+'_'+k]=vote(ctx,ptr,h,out['with_prior'],t[k],t['count'+k[-1]],guard)
        if j==2489:
            out['shift']=vote(np.roll(ctx,7,0),ptr,h,out['with_prior'],t['fit0'],t['count0'],guard)
            out['simple']=vote(ctx,ptr,h,out['local'],t['fit0'],t['count0'],guard)
            if name=='test' or name=='new':
                col=np.arange(len(x));col[o[1:]-1]=o[:-1]-1
                out['local8']=vote(ctx,ptr,h,out['local'],t['fit8'],t['count8'],guard)
        del t,ctx
    own=np.repeat(np.arange(len(x)),np.diff(ptr))
    assert all(np.isfinite(y).all() and np.allclose(np.bincount(own,weights=y,minlength=len(x)),np.diff(ptr)>0,atol=2e-6) for y in out.values())
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
