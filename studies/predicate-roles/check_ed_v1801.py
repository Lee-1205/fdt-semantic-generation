"""V1801. Fit joint semantic argument scores with document-disjoint context folds"""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==360 and plan['solve_cap']==18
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
from posterior_ed_v1761 import bank,columns,optimize
def main():
    a=load(1752,'observations')
    z=load(1757,'gloss')
    prior=load(1758,'bank');o=prior['o'];U=o[-1]
    m=load(1758,'scoring')
    lookup={pair:j for j,pair in enumerate(zip(m['f'],m['h']))}
    t=np.array([lookup[p]for p in zip(z['f'],z['h'])])
    natural=load(1752,'scoring')
    y=np.array([lookup[p]for p in zip(natural['f'],natural['h'])])[load(1752,'answers')['goal']]
    g=np.searchsorted(o,y,side='right')-1
    A=a['X'].astype('f');B=z['X'].astype('f')
    doc=a['doc'];fold=np.random.default_rng(1761).permutation(352)[doc]%5
    from objects_ed_v1801 import init,features,columns as arguments
    ext=init(load);near=features(ext,dict(load(1775,'fit')),tick)
    add=[]
    sequence=[];blocks=[];hit=[];length=[]
    for i in range(5):
        tick()
        fit=fold!=i;test=~fit
        assert not set(doc[fit])&set(doc[test])
        H=bank(A[fit],B,y[fit],t,U)
        f,b,q,r,tags=columns(H,A[test],g[test],o,tick)
        goal=b+y[test]-o[g[test]]
        assert np.array_equal(q[goal],y[test])
        add.append(arguments(ext,near[test],q,r,tick))
        sequence.append(y[test]);blocks.append(f);hit.append(goal-b);length.append(np.diff(o)[g[test]])
    design=np.vstack(blocks);width=np.concatenate(length)
    first=width.cumsum()-width
    row=np.repeat(np.arange(len(first)),width)
    from balance_ed_v1764 import balance
    mass=np.bincount(y)[np.concatenate(sequence)]
    assert len(mass)==len(first)
    # Repeat the standard columns and append aligned direct flanks or replace them.
    sides=load(1776,'sides')
    new=np.column_stack([sides[k+'_train']for k in ['left','right']])
    assert new.shape==(len(row),12) and tags[15:27]==['left']*6+['right']*6
    assert np.array_equal(fold,load(1761,'split')['fold'])
    context=np.column_stack([design,new])
    extra=np.vstack(add)
    assert extra.shape==(len(row),4)
    record('count',dict(n=len(sequence),coverage=(near>=0).sum(0).tolist()))
    del ext,A,B,H
    wa={};logs={}
    for k,features_ in [('right',extra[:,:2]),('both',extra)]:
        full=np.column_stack([context,features_])
        w,curve=balance(full,first,row,first+np.concatenate(hit),np.ones(len(first)),tick)
        wa[k]=w;logs[k]=curve
    save('weights',**wa)
    record('fit',dict(curves=logs,primary='both',n=len(first),folds=5,rows=len(row)))
main()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
