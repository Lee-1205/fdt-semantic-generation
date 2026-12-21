"""V1450. Agreement and degree for matrix adjectives from numeric channels."""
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
    assert free>105*2**30+14*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==396 and plan['solve_cap']==0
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
from concord_ed_v1321 import read_all
from operator_ed_v1327 import attach
from lexeme_ed_v1224 import realize
from family_ed_v1405 import recover,setup
from components_ed_v1096 import unit
from clause_ed_v1450 import join,extend
from scope_ed_v1416 import decode
g=read(1094,'grammar');tools=setup(g,read(1119,'spell'));roots=read(1096,'roots')
W=load(1096,'model')['lex'];R=load(1222,'map')['R']
def components(a,mark):
    tick()
    assert a.shape==(len(mark),2,192)
    out=[None]*len(mark)
    ix=np.flatnonzero(mark)
    if not len(ix):return out
    scores=unit(a[ix].reshape(-1,192)@R)@W.T
    assert np.isfinite(scores).all()
    row=np.arange(len(scores));win=scores.argmax(1)
    mx=scores[row,win];scores[row,win]=-2
    ok=(mx>.70)&(mx-scores.max(1)>.02)
    for j,i in enumerate(ix):
        l=2*j;r=l+1
        if not ok[r]:continue
        right=recover(roots[win[r]],g['tags'][mark[i]],g['tags'],tools)
        if not a[i,0].any():out[i]=right
        elif ok[l]:out[i]=roots[win[l]]+right
    return out
def labels(V,D,words):
    tick()
    q=V@D.T
    return [words[k]if mx>.99 else None for k,mx in zip(q.argmax(1),q.max(1))]
def trial(n,v):
    dest={1425:'control',1435:'transfer1',1444:'probe'}.get(v,n)
    z=dict(load(v,n+'_semantic'));style=dict(load(v,n+'_style'))
    lt=load(v,n+('_grammar'if v==1403 else '_operator'))['level']
    assert set(style)=={'short','tiny'}
    t=dict(load(1449,dest+'_scope'));m=dict(load(1449,dest+'_parent'))
    moved=load(1449,dest+'_topology')['transferred']
    if moved.any():
        # The child should have no information about the tense or placement of
        # the displaced parent auxiliary, even during the ordering operation.
        assert (z['kind'][moved]==13).all() and t['suppress'][moved].all()
        assert v!=1403
        owners=np.repeat(np.arange(len(z['modes'])),np.diff(z['offset']))
        z['modes'][owners[moved],0]=False
        assert not lt[np.isin(owners,owners[moved])].any()
        z['offset']=np.r_[0,np.cumsum(np.bincount(owners[~moved],minlength=len(z['modes'])))]
        for k in set(z)-{'modes','offset'}:z[k]=z[k][~moved]
        style={k:x[~moved]for k,x in style.items()};lt=lt[~moved]
        for k in ('suppress','post'):t[k]=t[k][~moved]
    y=attach(z,read_all(z,style,load,read,guard,tick)['plain'],lt)
    if v==1403:
        c=load(1405,n+'_components')
        y=realize(z,y,components(c['vec'],c['mark']))
    result=extend(z,y,t,m,load,read,tick,dict(load(1449,dest+'_predication')))
    active=load(1449,dest+'_topology')['active']
    assert len(active)==len(result['normal']) and not m['enabled'][~active].any()
    # A retired false argument is not a second proposition. Keep its index in the audit only.
    for key in ('normal','local','affirm_matrix','affirm_child','swap_reporter','no_reporter'):
        assert len(result[key])==len(active)
    outs={key:[x for i,x in enumerate(result[key]) if active[i]] for key in
        ('normal','local','affirm_matrix','affirm_child','swap_reporter','no_reporter')}
    tick();record(dest,outs)
for s,v in [('probe',1444),('probe',1435),('probe',1425),('dev',1403),('transfer',1403)]:trial(s,v)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
