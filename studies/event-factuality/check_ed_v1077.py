"""V1077. Validate progressive alternations of training-derived predicate cues using sense inventory overlap."""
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
V=json.loads((A/'ed_v900_dec17/keys.json').read_bytes())['vocab']
L={w:i for i,w in enumerate(V)}
g=np.load(A/'ed_v942_dec17/definition.npz')
ptr=g['ext'];ix=g['more']
def tags(i):return set(ix[ptr[i]:ptr[i+1]].tolist())
t=np.load(A/'ed_v998_dec17/memory2489.npz')['lex']
e=np.load(A/'ed_v1063_dec17/evidence.npz')
proto=e['centers'];c=e['cls']
assert (c[:-1]>0).all() and c[-1]==0
# Require a lexical match and a base/past pair from the same training group.
top=proto@t.T;roots=top.argmax(1)
assert np.all(top.max(1)>.998)
def gerund(w):
    if w.endswith('e') and not w.endswith('ee'):return w[:-1]+'ing'
    vowel=set('aeiou')
    if len(w)>2 and w[-1] not in vowel|set('wxy') and w[-2] in vowel and w[-3] not in vowel and sum(a in vowel for a in w)==1:
        return w+w[-1]+'ing'
    return w+'ing'
rows=[]
for k in sorted(set(c[:-1].tolist())):
    ids=np.flatnonzero(c==k)
    if len(ids)!=2:continue
    a=min(ids,key=lambda j:len(V[roots[j]]))
    w=V[roots[a]]
    q=gerund(w)
    if q not in L or not tags(roots[a])&tags(L[q]):continue
    rows.append([w,q,int(a),k])
assert len(set(r[1]for r in rows))==len(rows)
alias=np.full(len(V),-1,'i')
for w,q,j,k in rows:alias[L[q]]=j
with (root/'alias.npy').open('xb')as f:np.save(f,alias)
with (root/'forms.json').open('x')as f:json.dump(rows,f)
print(len(rows))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
