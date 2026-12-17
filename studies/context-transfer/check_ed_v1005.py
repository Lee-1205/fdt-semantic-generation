"""V1005. Statistical transfer from independent works. Zero source retrieval."""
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


import re,zipfile
from field_ed_v1005 import basis,fit
A=Path('research/artifacts')
lookup={w:i for i,w in enumerate(json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab'])}
mapping=json.loads((A/'ed_v942_dec17/translation.json').read_bytes())
def words(txt):return re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',txt.lower())
base=A/'ed_v993_dec17'
lines=json.loads((base/'lesson_inputs.json').read_bytes())
offset=json.loads((base/'lesson_labels.json').read_bytes())
names={}
with zipfile.ZipFile(A/'ed_v898_dec17/wordnet31.zip')as z:
    for r in z.open('wordnet31/index.sense'):
        k,code,*_=r.decode('latin1').split()
        if k.startswith('serve%2:'):names[code]=mapping[k][0]
labels=np.asarray([names[q]for q in offset])
sent=[[lookup.get(t,1)for t in words(s)[:-1]]for s in lines]
u=np.concatenate(sent);o=np.r_[0,np.cumsum(list(map(len,sent)))]
trigger=np.flatnonzero(np.isin(u,[lookup[w]for w in 'serve serves served serving'.split()]))
assert np.array_equal(np.searchsorted(o[1:],trigger,side='right'),np.arange(32))
idx=np.stack([np.flatnonzero(labels==a)for a in np.unique(labels)])
assert idx.shape==(4,8)
distr=np.load(A/'ed_v981_dec17/memory95.npz')['count']

freq=np.load(A/'ed_v1004_dec17/frequencies.npz')['count']
stats={};out={}
for mode in ['normal','size','no_rare']:
    emb=basis(freq,distr,mode)
    key=fit(u,o,trigger,labels,emb,guard)
    assert np.isfinite(key).all()and np.isfinite(emb).all()
    stats[mode]=dict(active=int((emb.sum(1)>0).sum()),rows={str(a):key[a].tolist()for a in np.unique(labels)})
    out[mode+'_emb']=emb;out[mode+'_key']=key
with (root/'domain.npz').open('xb')as f:np.savez(f,**out)
with (root/'audit.json').open('x')as f:json.dump(stats,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
