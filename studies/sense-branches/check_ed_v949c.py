"""V949. Masked center, substitution profiles of all words from position-specific usage."""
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


from substitute_ed_v949 import respond as old
from substitute_ed_v949b import respond
A=Path('research/artifacts/ed_v900_dec17')
u=np.load(A/'split.npz');x=u['ids'];o=u['offsets']
vocab=json.loads((A/'keys.json').read_bytes())['vocab']
ok=np.array([w.isalpha()and w.isascii()and len(w)>1 for w in vocab])
g=dict(np.load(A.parent/'ed_v949_dec17/stat.npz'))
assert np.array_equal(g['target'],np.flatnonzero(ok&(g['frequency']>=4)))
assert np.array_equal(g['frequency'],np.bincount(x[:o[28888]],minlength=len(vocab)))

xs=x[o[32229]:];offs=o[32229:]-o[32229]
p1=old(xs[:offs[17]],offs[:18],g,guard)
p2=old(xs[:offs[48]],offs[:49],g,guard)
diffs={k:[int((v!=p2[k][:len(v)]).sum()),float(abs(v-p2[k][:len(v)]).max())]for k,v in p1.items()if len(v)<=len(p2[k])}
with (root/'diagnostic.json').open('x')as f:json.dump(diffs,f)
out=respond(xs,offs,g,guard)
probe=respond(xs[:offs[17]],offs[:18],g,guard)
for k,v in probe.items():assert np.array_equal(out[k][:len(v)],v)
tail=respond(xs[offs[-36]:],offs[-36:]-offs[-36],g,guard)
assert np.array_equal(tail['ptr'],out['ptr'][offs[-36]:]-out['ptr'][offs[-36]])
for k in ['prob','col']:assert np.array_equal(tail[k],out[k][-len(tail[k]):])
count=np.diff(out['ptr'])
assert np.allclose(np.bincount(np.repeat(np.arange(len(count)),count),weights=out['prob'],minlength=len(count)),count>0)
with (root/'responses.npz').open('xb')as f:np.savez(f,**out)
with (root/'audit.json').open('x')as f:json.dump(dict(train_sentences=28888,rows=len(xs),targets=len(g['target']),edges=len(g['value']),
          active=int((count>0).sum()),mass=len(out['prob']),width=np.percentile(count,[0,25,50,75,95,100]).tolist()),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
