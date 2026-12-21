"""V1556. Additional combinations and all historical excluded-part natural sentences with the nominated inflected forms."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==1 and plan['solve_cap']==0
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
from itertools import product
def panel():
    # No type, direction or inflection labels reach the reader.
    rows=[];meta=[]
    ref=[('purchase','purchased'),('sell','sold'),('borrow','borrowed'),('loan','loaned')]
    frames=[('Rebecca','Alice','Tony','bottles'),('Martha','Max','Anna','tables'),
        ('Tina','Carl','Ellen','watches'),('Frank','Lisa','Norman','computers')]
    for i,(u,a,b,w) in enumerate(frames):
        for j,s,neg in product(range(4),range(2),range(2)):
            root0,verb=ref[j]
            source,dest=(a,b)if s else (b,a)
            x,y,prep=(source,dest,'to')if j%2 else(dest,source,'from')
            v='did not '+root0 if neg else verb
            vp='were '+('not 'if neg else '')+verb
            t=['six','four'][i%2]+' '+w
            for form,f in enumerate(([x,v,t,prep,y],[t,vp,prep,y,'by',x],[x,v,t],[t,vp,'by',x,prep,y])):
                rows.append(' '.join([u,'said that',*f,'yesterday','.']).split())
                meta.append([i,j,s,neg,form])
    assert len(rows)==len(set(map(tuple,rows)))==256
    prior={tuple(a)for a in read(1549,'source')}
    assert not any(tuple(a)in prior for a in rows)
    v=read(900,'keys')['vocab'];q=load(979,'rows');o=q['o'];x=q['x'];p=q['part']
    words='bought purchased borrowed sold lent loaned received sent gave handed'.split()
    ids=np.flatnonzero((p>=85)&(p<95)&np.maximum.reduceat(np.isin(x,[v.index(u)for u in words]),o[:-1]))
    assert len(ids)==2107
    tick()
    for i in ids:
        rows.append([v[j] for j in x[o[i]:o[i+1]]])
        meta.append([-1,int(i),-1,-1,-1])
    order=np.random.default_rng(1556).permutation(len(rows))
    record('source',[rows[j] for j in order]);record('labels',[meta[j]for j in order])
    record('contract',dict(roots=ref,frames=frames,filter_words=words,natural=len(ids),
       conditions='all matching, historical annotations not used. Lowercase word-number input. No punctuation or length oracle. Compare whole, record omissions.'))
panel()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
