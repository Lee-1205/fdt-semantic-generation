"""V1867. Numeric role memory. Reversed start roles, missing first mention, erase query, reverse document order"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+4*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2100 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
# First relation per numerical entity within this document. No stored text.
# Measure identity across event roles, not aliases or same-name disambiguation.
q=dict(load(1865,'packet1860'))
z=dict(load(1861,'documents'))
assert q['roles'].shape[1:]==(9,192) and z['q'].size==0
def process(j,swap=False,short=False,erase=False):
    tick()
    order=z['s'][z['o'][j]:z['o'][j+1]]
    query=order[-1]
    v=q['roles'][query,3].copy()
    if erase:v[:]=0
    assert bool(q['names'][query,3]) and q['valid'][query]
    # Online dictionary. Entries store role plus a vector only. No mention keys.
    entries=np.zeros((128,192),'f');role=np.zeros(128,'i1');size=0
    # Sequential updates for start of each document. Repeated identical
    # vectors subsequently matched using cosine threshold, including distractors.
    for k in range(0,len(order)-1,512):
        tick()

        idx=order[k:min(k+512,len(order)-1)]
        eligible=q['valid'][idx]&q['names'][idx,3]&q['names'][idx,6]
        if short and k==0:eligible[0]=False
        R=q['roles'][idx[eligible]][:,[3,6]].copy()
        if k==0 and swap and eligible[0]:R[0]=R[0,::-1]
        A=R.reshape(-1,192)
        S=A@entries[:size].T
        new=np.flatnonzero((S<.99).all(1))
        for t in new:
            x=A[t]
            if size and (entries[:size]@x>=.99).any():continue
            assert size<128
            entries[size]=x;role[size]=1+t%2;size+=1
    similarity=entries[:size]@v
    h=np.flatnonzero(similarity>=.99)
    return (int(role[h[0]])if len(h)==1 else 0,size,float(np.max(similarity,initial=-1)))
count=len(z['o'])-1
rows=[]
for name,kw in [('normal',{}),('flip',{'swap':True}),('omit',{'short':True}),('erase',{'erase':True})]:
    rows.append([process(j,**kw) for j in range(count)])
back=[process(j)for j in reversed(range(count))]
assert rows[0]==back[::-1]
save('trace',trial=np.asarray(rows),reversed=np.asarray(back))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
