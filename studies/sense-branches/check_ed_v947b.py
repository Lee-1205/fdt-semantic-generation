"""V947. Induce ego communities with no class targets. Keep all supported children."""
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


from ego_ed_v947b import train,read
A=Path('research/artifacts/ed_v900_dec17')
u=np.load(A/'split.npz')
x=u['ids'];o=u['offsets'];vocab=json.loads((A/'keys.json').read_bytes())['vocab']
ok=np.array([v.isascii()and v.isalpha()and len(v)>1 for v in vocab])
g=train(x[:o[28888]],o[:28889],ok,guard)
guard()
assert np.isfinite(g['weight']).all()
assert np.array_equal(np.bincount(g['cluster']),g['support'])
assert np.array_equal(np.bincount(g['null']),g['support'])
width=np.array([len(np.unique(g['cluster'][l:h]))for l,h in zip(g['ptr'],g['ptr'][1:])])
assert width.sum()==len(g['support'])
with (root/'structure.npz').open('xb')as f:np.savez(f,**g)
g=dict(np.load(root/'structure.npz'))
xs=x[o[32229]:];offs=o[32229:]-o[32229]
val=read(xs,offs,g,guard)
sub=val['site']<offs[100]
again=read(xs[:offs[100]],offs[:101],g,guard)
assert all(np.array_equal(v[sub],again[k])for k,v in val.items())
s=np.repeat(np.arange(len(offs)-1),np.diff(offs))
i=val['site'];j=val['neighbor_position']
assert np.array_equal(s[i],s[j])and not (xs[i]==xs[j]).any()
assert np.array_equal(xs[j],g['neighbor'][val['edge']])
with (root/'activation.npz').open('xb')as f:np.savez(f,**val)
ex={}
for k,w in enumerate(g['word']):
    if vocab[w]not in 'order light charge book bank saw field interest form run paper school bridge money work capital court'.split():continue
    l,r=g['ptr'][k:k+2]
    cl=g['cluster'][l:r];members=[]
    for j in np.unique(cl):
        z=l+np.flatnonzero(cl==j)
        members.append([vocab[h]for h in g['neighbor'][z[np.argsort(-g['weight'][z])[:10]]]])
    ex[vocab[w]]=members
with (root/'examples.json').open('x')as f:json.dump(ex,f,indent=1)
with (root/'audit.json').open('x')as f:json.dump(dict(eligible=len(width),active=int((width>0).sum()),partitioned=int((width>=2).sum()),total=int(width.sum()),largest=int(width.max()),edges=len(g['neighbor']),sites=len(np.unique(i)),nontrivial=int((g['cluster']!=g['null']).sum())),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
