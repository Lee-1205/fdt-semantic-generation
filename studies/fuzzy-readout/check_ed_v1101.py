"""V1101. Build dictionary parent targets from natural training labels only, withhold both root partitions. No per-word exceptions or development labels."""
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
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)
from collections import Counter,defaultdict
import zipfile
A=Path('research/artifacts')
def get(f):return json.loads((A/f).read_bytes())
mapping=get('ed_v942_dec17/translation.json')
by_id={};syn={};parents={}
with zipfile.ZipFile(A/'ed_v898_dec17/wordnet31.zip')as z:
    for ln in z.open('wordnet31/index.sense'):
        k,off,*_=ln.decode('latin1').split()
        if k not in mapping:continue
        pos={'1':'n','2':'v'}[k.split('%')[1][0]]
        pair=(pos,off);h=mapping[k][0]
        assert h not in by_id or by_id[h]==pair
        by_id[h]=pair
    for pos in ['noun','verb']:
        for j,ln in enumerate(z.open('wordnet31/data.'+pos)):
            if not j%4096:guard()
            if ln.startswith(b' '):continue
            a=ln.decode('latin1').split('|')[0].split()
            k=(a[2],a[0]);ix=4+int(a[3],16)*2
            syn[k]=[w.lower()for w in a[4:ix:2]if w.isascii()and w.isalpha()and len(w)>1]
            parents[k]=[(a[t+2],a[t+1])for t in range(ix+1,ix+1+4*int(a[ix]),4)if a[t]=='@']
assert len(by_id)==70184

words=['']*70184
for h,k in by_id.items():
    choices=[w for p in parents[k] for w in syn.get(p,[]) if w not in syn[k]]
    if choices:words[h]=choices[0]
b=load(1087,'train')
natural=b['src']==0
ix=b['at'][natural];h=b['h'][natural]
s=load(1100,'fit_audit')
families=load(1096,'model')['train']
pr=s['family'][ix];st=s['static'][ix]
assert len(ix)==len(np.unique(ix))==88286 and np.array_equal(b['x'][:677149],s['surface'])
assert (h>=0).all()and h.max()<len(words)
# Exclude even a surface with an alternative parse in a withheld root.
blocked=((pr>=0)&~families[pr])|((st>=0)&~families[st])
safe=(pr>=0)&~np.isin(s['surface'][ix],s['surface'][ix[blocked]])
assert families[pr[safe]].all()
cnt=Counter(words[i] for i in h[safe] if words[i])
out=sorted(w for w,n in cnt.items()if n>=3)
ids={w:i for i,w in enumerate(out)}
target=np.array([ids.get(words[i],-1)for i in h],'i')
keep=safe&(target>=0)
assert (np.bincount(target[keep])>=3).all()
save('targets',at=ix[keep],y=target[keep])
record('vocab',out)
record('score_only',words)
record('stats',dict(annotated=len(ix),known=int((pr>=0).sum()),safe=int(safe.sum()),
    used=int(keep.sum()),n_output=len(out),n_roots=len(np.unique(pr[keep])),n_spell=len(np.unique(s['surface'][ix[keep]]))))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
