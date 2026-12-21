"""V1761. Learn grouped conditional scores with five document folds and four refitted controls"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1637 import Watch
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
    assert free>82*2**30+512*2**20+40*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==175 and plan['solve_cap']==45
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
    blocks=[];hit=[];length=[]
    for i in range(5):
        tick()
        fit=fold!=i;test=~fit
        assert not set(doc[fit])&set(doc[test])
        H=bank(A[fit],B,y[fit],t,U)
        f,b,q,r,tags=columns(H,A[test],g[test],o,tick)
        goal=b+y[test]-o[g[test]]
        assert np.array_equal(q[goal],y[test])
        blocks.append(f);hit.append(goal-b);length.append(np.diff(o)[g[test]])
    design=np.vstack(blocks);width=np.concatenate(length)
    first=width.cumsum()-width
    row=np.repeat(np.arange(len(first)),width)
    wa=[];logs={}
    for key,omit in [('joint',[]),('no_c',['cue']),('no_side',['left','right']),('no_mark',['grammar']),('freq',['cue','left','right','grammar'])]:
        keep=~np.isin(tags,omit)
        w,h=optimize(design[:,keep],first,row,first+np.concatenate(hit),tick)
        logs[key]=h
        v=np.zeros(len(tags));v[keep]=w;wa.append(v)
    H=bank(A,B,y,t,U)
    assert np.array_equal(np.column_stack([H['natural_count'],H['gloss_count']]),prior['counts'])
    save('decoder',weights=np.stack(wa),o=o,p=prior['p'],pw=prior['pw'],**H)
    save('split',doc=doc,fold=fold)
    record('fit',dict(positions=len(y),comparisons=len(row),evidence=tags,methods=list(logs),history=logs,
        steps_per_method=9,lambda_l2=10,folds=np.bincount(fold).tolist(),scope='fixed training inventory, centers and counts exclude held documents'))
main()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
