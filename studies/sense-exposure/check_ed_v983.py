"""V983. Frozen transfer test from nested English samples and a second labeled training source. No reference at inference."""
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


A=Path('research/artifacts')
from association_ed_v982 import compile_space,infer,supervised
from grammar_ed_v966 import posterior
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
def inputs(name,src):
    if name=='corpus':
        r=np.load(A/'ed_v945_dec17/predictions.npz')
        u=np.load(A/'ed_v900_dec17/split.npz')
        o=u['offsets'];x=u['ids'][o[32229]:];o=o[32229:]-o[32229]
        h=r['address']
    else:
        r=np.load(A/('ed_v%d_dec17/scoped.npz'%src))
        o,x,h=r['o'],r['x'],r['key']
    u=np.load(A/'ed_v973_dec17/scores.npz') if name=='new'else np.load(A/('ed_v967_dec17/'+name+'.npz'))
    ptr=r['ptr']
    assert len(ptr)==len(x)+1 and ptr[-1]==len(h) and len(x)==o[-1]
    return (x,o,ptr,h),dict(raw=r['no_prior'],local=u['local'],joint=u['joint'])
samples={name:inputs(name,src)for name,src in [('new',973),('switch',956),('repeat',959),('corpus',945)]}
for n in [5,25,95]:
    guard()
    bank=dict(np.load(A/('ed_v981_dec17/memory%d.npz'%n)))
    space=compile_space(g,bank,guard)
    for name,(inp,scores)in samples.items():
        x,o,ptr,h=inp
        ans=infer(*inp,g,space,guard)
        assert np.isfinite(ans).all()
        stop=o[4];last=ptr[stop]
        check=infer(x[:stop],o[:5],ptr[:stop+1],h[:last],g,space,guard)
        assert np.allclose(ans[:last],check,atol=1e-6)
        scores['scale%d'%n]=ans
    del space,bank
for k in ['manual','all']:
    z=dict(np.load(A/('ed_v982_dec17/'+k+'.npz')))
    for name,(inp,scores)in samples.items():
        scores[k]=supervised(*inp,z,guard)
        guard()
    del z
for name,(inp,scores)in samples.items():
    x,o,ptr,h=inp;own=np.repeat(np.arange(len(x)),np.diff(ptr))
    out={k:scores[k]for k in ('raw','local','joint')}
    def vote(q,base='local'):
        return posterior(own,np.log(np.maximum(scores[base],1e-27))+q,len(x))
    for n in (5,25,95):
        out['s%d'%n]=vote(2*scores['scale%d'%n])
    for key in ['manual','all']:
        out[key]=vote(.7*scores[key])
    rg=np.random.default_rng(983)
    a=scores['scale95'];b=scores['all']
    out['expanded']=vote(2*a+.7*b)
    out['with_prior']=vote(2*a+.7*b,'joint')
    # Preserves per-site spread, destroys sense correspondence. Diagnostic only.
    order=np.lexsort((rg.random(len(a)),own))
    out['shuffled']=vote(2*a[order]+.7*b[order])
    assert all(np.isfinite(v).all() and np.allclose(np.bincount(own,weights=v,minlength=len(x)),np.diff(ptr)>0,atol=1e-6)for v in out.values())
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
