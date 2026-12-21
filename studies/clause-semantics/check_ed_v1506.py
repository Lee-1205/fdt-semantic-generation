"""V1506. Split root priors by TRAIN documents. Keep the artifact path separate from membership arrays."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==0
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

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
from collections import Counter,defaultdict
from pool_ed_v1139 import family,norm
z=dict(load(1113,'train'));g=read(1094,'grammar');B=load(1113,'bank')['B']
lines=read(1093,'train_words');docs=read(1093,'train_docs');names=read(1140,'keys')
doc=np.repeat(np.unique(docs,return_inverse=True)[1].reshape(-1),np.diff(z['o']))
words=family(lines,z['g'],g,guard);pool=defaultdict(lambda:defaultdict(list))
for ix in np.flatnonzero((z['pw'].max(1)==0)&(z['cw'].max(1)>0)):
    if words[ix]in names:pool[words[ix]][int(doc[ix])].append(ix)
h=[[],[],[]];support=[]
for w in names:
    guard()
    group=pool[w];assert len(group)>=3
    samples=np.array([np.bincount(z['c'][group[d]].ravel(),weights=z['cw'][group[d]].ravel(),minlength=len(B))/len(group[d])for d in sorted(group)])
    support.append([len(samples),sum(map(len,group.values()))])
    for p,H in zip(h,[samples[::2],samples[1::2],samples]):p.append(H.mean(0))
def project(H):
    tick()
    x=np.asarray(H,'f');ix=np.argsort(-x,axis=1,kind='stable')[:,:24]
    return norm(np.einsum('ij,ijk->ik',norm(np.take_along_axis(x,ix,axis=1)),B[ix]))
L,R,F=map(project,h)
old=dict(load(1140,'pool'))
assert np.array_equal(support,old['counts']) and np.allclose(F,old['P'],atol=1.e-6)
score=L@R.T
def confidence(S):
    i=S.argmax(1);v=S.max(1);delta=v-np.partition(S,-2,axis=1)[:,-2]
    return (i==np.arange(len(i))),v,delta
a,b,c=confidence(score);d,e,f=confidence(score.T)
# No rejected lexical entry may be rebound to another name on the opposite side.
ok=a&d&(b>.70)&(np.minimum(c,f)>.02)
save('fit',left=L,right=R,ok=ok,support=np.array(support),score=score)
uniq={w.lower()for s in lines for w in s}
pfx=Counter(w.split('-')[0] for w in uniq if w.count('-')==1 and all(k.isalpha() for k in w.split('-')))
prefix=sorted(w for w,n in pfx.items()if n>=3 and w in read(1096,'roots')and len(w)>=2)
alt=sum(tuple(w.lower() for w in s[i:i+3])==('whether','or','not')for s in lines for i in range(len(s)-2))
assert alt>=3
record('ops',dict(prefix=prefix,types=[pfx[w]for w in prefix],alt=alt))
record('report',dict(groups=len(names),lr=int(a.sum()),rl=int(d.sum()),mutual=int((a&d).sum()),accepted=int(ok.sum()),permitted=[w for w,t in zip(names,ok) if t],documents=len(set(docs))))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
