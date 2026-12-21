"""V1585. Two-by-two contextual contrast. Train stream only."""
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
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>102*2**30+512*2**20+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==8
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
def pack_numeric(name,**kw):
    guard()
    # Upper bound on the uncompressed size plus header per attribute before writing.
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + sum(v.nbytes+2048 for v in kw.values()) + 2**18 < plan['output_mib']*2**20
    with (root/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
save=pack_numeric

from separate_ed_v1585 import surround,fit,project
from collections import defaultdict
def main():
    t=dict(load(1354,'objective'));a=dict(load(1354,'audit'));doc=a['doc']
    T=t['trip'];n=len(t['site']);assert n==23822
    links=defaultdict(set)
    for i,j,k in T:
        links[i].add(j);links[j].add(i)
    pairs=set()
    rng=np.random.default_rng(1585)
    for j0,(i,j,k) in enumerate(T):
        if j0%1024==0:guard()
        options=[v for v in sorted(links[k]) if doc[v]!=doc[i]and doc[v]!=doc[j]]
        if options:
            v=options[int(rng.integers(len(options)))]
            s,r=sorted([sorted([i,j]),sorted([k,v])])
            pairs.add(tuple(s+r))
    q=np.asarray(sorted(pairs),'i')
    assert (np.diff(np.sort(doc[q],1),axis=1)>0).all()
    word=a['surface'];assert np.all(word[q]==word[q[:,:1]])
    m,b,c=np.unique(word[q[:,0]],return_inverse=True,return_counts=True)
    weight=1./np.sqrt(c[b.ravel()])
    wrong=q.copy()
    swaps=rng.integers(1,4,len(q))
    index=np.arange(len(q));wrong[:,1],wrong[index,swaps]=q[index,swaps],q[:,1]
    assert np.array_equal(np.sort(q,1),np.sort(wrong,1))
    e=load(1356,'encoded');x=e['X'][e['a'],:594];tick()
    z=load(1100,'fit')
    o=load(1354,'boundaries')['o']
    u=t['site'];R=surround({k:z[k]for k in ('p','pw')},o,u,load(1113,'bank')['B'],guard)
    F=np.column_stack((x[:,201:],R))
    model=dict(center=F.mean(0))
    ans={}
    for name,t0,width in [('near',q,393),('null',wrong,393),('sides',q,585),('wrong',wrong,585)]:
        tick(1,2)
        model[name],ans[name]=fit(F[:,:width],t0,weight,guard)
    for name,W in project(x,R,model).items():
        tick()
        assert W.shape==(n,64) and np.isfinite(W).all()
        l,r,s,v=W[q.T]
        dots=lambda a,b:(a*b).sum(1)
        scores=np.column_stack((dots(l,r)+dots(s,v),dots(l,s)+dots(r,v),dots(l,v)+dots(r,s)))
        ties=scores>=scores.max(1,keepdims=True)-1e-6
        ans[name]['fit_micro']=float((ties[:,0]/ties.sum(1)).mean())
    save('metric',**model)
    save('train',quad=q,swap=swaps.astype('i1'))
    record('audit',dict(rows=len(q),words=len(m),distinct_sites=len(np.unique(q)),docs=len(np.unique(doc[q])),models=ans))
    record('policy',dict(main='Compare sides against wrong and the original final Kc across all spellings and excluded training families. Compare near against null. Same V1584 protocol. Complement with untrained neighbor features, neighbor overlap, previous models and trajectories. No model adoption based on these comparisons.',seed=1585,primary_channels=['near','sides'],weight='reciprocal square root of within-spelling quartet count',controls=['null','wrong']))
main()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
