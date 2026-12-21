"""V1768. Contextual reading and interventions on numeric predicate packets"""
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
    assert free>82*2**30+512*2**20+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==30 and plan['solve_cap']==0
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
from context_verb_ed_v1768 import features,addresses
from posterior_ed_v1761 import columns,predict
from morph_ed_v1094 import TARGET
def decide():
    tags=read(1094,'grammar')['tags']
    with load(1734,'states')as packet:
        z={k:packet[k]for k in ['p','pw','o','C','g']}
    with load(1735,'inspect')as locs:
        verb=locs['sites'][:,1]
        edits=locs['repairs']
    assert np.all((verb>=z['o'][:-1])&(verb<z['o'][1:]))
    rows=np.flatnonzero(edits>=0)
    with load(1734,'options')as options:
        for dst,src in [('p','membership'),('pw','weight')]:
            z[dst][rows]=options[src][rows,edits[rows]]
    marks=np.array([1+TARGET.index(t)if t in TARGET else 0 for t in tags])
    z['mark']=marks[z['g']]
    H=dict(load(1761,'decoder'));k=addresses(z,H,tick)[verb]
    assert (k>=0).all()
    B=load(1113,'bank')['B']
    X=features(z,z['o'],verb,B,tick).astype('f2').astype('f')
    M=load(1764,'weights')['matrix']
    F,begin,j,row,tags=columns(H,X,k,H['o'],tick)
    n=H['natural_count'][j];h=H['gloss_count'][j]
    frequent=np.where(np.add.reduceat(n,begin)[row]>0,n,h)
    pred=[predict(frequent[:,None],begin,j,np.ones(1))]
    for coeff in M:pred.append(predict(F,begin,j,coeff))
    # Same inferred predicate and same receiver frame. Transfer only the sense decision.
    peer=np.arange(len(verb))^1
    assert np.all(k==k[peer])
    pred.extend([pred[1][peer],pred[3][peer]])
    # Exchange only the contextual fuzzy channel across the same adjacent frames.
    ix=begin[peer[row]]+np.arange(len(j))-begin[row]
    assert np.array_equal(j,j[ix])
    for field in ['cue','left','right','grammar']:
        sel=np.array([s==field for s in tags])
        Z=F.copy();Z[:,sel]=F[ix][:,sel]
        pred.append(predict(Z,begin,j,M[0]))
    val=np.stack(pred,1)
    save('decisions',pred=val,group=k)
    vectors=load(1767,'lexical')['vectors']
    names=['common','regular','mild','mid','full','swap','mid_swap','cue','left','right','grammar']
    assert val.shape==(len(k),len(names))
    save('emissions',**{name:vectors[v]for name,v in zip(names,val.T)})
    record('protocol',dict(names=names,rows=len(k),types=len(np.unique(k)),edits=len(rows)))
decide()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
