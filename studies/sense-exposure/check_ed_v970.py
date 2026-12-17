"""V970. Context residual vs priors without changing a network or using a label."""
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


from residual_ed_v970 import split
A=Path('research/artifacts')
z=dict(np.load(A/'ed_v966_dec17/model.npz'))
p0=np.load(A/'ed_v969_dec17/prior.npz')['prior']
for name,source in [('switch','956'),('repeat','959'),('corpus','945')]:
    guard()
    if name=='corpus':
        r=dict(np.load(A/'ed_v945_dec17/predictions.npz'))
        d=np.load(A/'ed_v900_dec17/split.npz')
        u=d['offsets']
        x=d['ids'][u[32229]:];o=u[32229:]-u[32229]
        f=np.load(A/'ed_v913_dec17/unlabeled.npz')
        assert np.array_equal(f['positions'],np.arange(u[30894],u[-1]))
        kc=f['features'][u[32229]-u[30894]:,224:264].astype('f')**2
        h=r['address']
    else:
        r=dict(np.load(A/('ed_v'+source+'_dec17/scoped.npz')))
        x=r['x'];o=r['o'];kc=r['context'];h=r['key']
    ptr=r['ptr'];p=r['no_prior']
    assert ptr[-1]==len(h) and o[-1]==len(ptr)-1==len(x)==len(kc)
    u=np.load(A/('ed_v967_dec17/'+name+'.npz'))
    if name!='corpus':assert np.allclose(r['base'],p0[x],atol=2.e-6)
    out=split(x,ptr,h,u['local'],kc,p0[x],z)
    assert all(np.isfinite(v).all() for v in out.values())
    stop=o[6];last=ptr[stop]
    again=split(x[:stop],ptr[:stop+1],h[:last],u['local'][:last],kc[:stop],p0[x[:stop]],z)
    assert all(np.array_equal(out[k][:last],again[k])for k in out)
    with (root/(name+'.npz')).open('xb')as f:np.savez(f,**out)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
