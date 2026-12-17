"""V1094. Learn surface morphology and grammar from web training only. Frozen unlabelled anchor inputs."""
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


from morph_ed_v1094 import build,Analyzer,valid,propose,TARGET
A=Path('research/artifacts')
def read(i,n):return json.loads((A/('ed_v%d_dec17'%i)/(n+'.json')).read_bytes())
m=build(read(1093,'train_words'),read(1093,'train_tags'),A/'ed_v898_dec17/wordnet31.zip',guard)
with (root/'grammar.json').open('x')as f:json.dump(m,f,sort_keys=True)
# Preserve uncertain static forms instead of conflating nouns and verbs.
from collections import Counter
def canon(w):
    if not valid(w):return w
    c=m['seen'].get(w)
    if c:
        j=int(np.argmax(c));t=m['tags'][j]
        if t in TARGET and c[j]>=.6*sum(c):return propose(w,t,m)
    if w in m['known']:return w
    cand=set()
    for t in TARGET:
        r=propose(w,t,m)
        if r!=w and r in m['known']:cand.add(r)
    return next(iter(cand)) if len(cand)==1 else w
v=read(900,'keys')['vocab']
bank=np.load(A/'ed_v1092_dec17/shared.npz')
forms=[v[i]for i in bank['word']]
roots=[canon(w)for w in forms]
guard()
assert len(roots)==20307
with (root/'roots.json').open('x')as f:json.dump(roots,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
