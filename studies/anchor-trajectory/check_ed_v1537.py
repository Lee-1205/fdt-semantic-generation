"""V1537. Encode two-party phrase and time as a separate structural control, without transaction labels."""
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
    assert free>105*2**30+17*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==6 and plan['solve_cap']==0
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

from link_ed_v1463 import Evidence
from detail_ed_v1507 import extend
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
code=dict(load(1165,'codes'));B=load(1113,'bank')['B'];cls=read(1144,'classes')
fit=dict(load(1506,'fit'));keys=read(1140,'keys');ops=read(1506,'ops')

from fields_ed_v1479 import build
from ditransitive_ed_v1484 import repair
from parenthesis_ed_v1494 import attach
from grammar_ed_v1513 import grammar,restore_head
temp=read(1477,'temporal');ev=dict(load(1481,'evidence'))
def bind(name,lines,a,t):
    tick()
    before=t['rows'][t['select']]
    rows,status=repair(lines,a,before,g,index,code,B,ev,guard,temp)
    raw=[w.lower() for row in lines for w in row]
    rows=restore_head(raw,a,g,rows)
    tick()
    x,audit=build(lines,a,rows,g,cls,index,code,B,read(1317,'map')['index'],guard,temp)
    d=attach(x,lines,{},lines,a,a,rows,g,index,code,B,guard)
    tick()
    msg,invalid=grammar(d,audit,lines,a,g,index,code,B,fit,keys,ops,guard)
    assert all(np.isfinite(v).all() and v.dtype.kind in 'bfi'for v in msg.values())
    save(name+'_audit',**audit,repair=status,invalid=invalid)
    save(name,**msg)

    tick()
    z=dict(load(1536,'states'))
    assert np.array_equal(z['g'],a.g)
    r=rows[:,5]
    j=np.arange(len(r))
    prep=np.array([index[s] for s in ('from','to')])
    ref=load(1528,'vectors')['residual'][prep]
    V=np.column_stack([z['res'],np.eye(49,dtype='f')[a.g]])
    end=np.zeros((len(rows),3,241),'f')
    for i,k in enumerate(r):
        if k+4!=a.ub[k]-1 or raw[k+3] not in temp or raw[k+4]!='.':continue
        if g['tags'][a.g[k+1]] not in ('IN','TO') or not np.all(V[k+1:k+4,:192].any(1)):continue
        if not (raw[k+2].isalpha() and (g['tags'][a.g[k+2]] in ('NNP','NN','PRP') or lines[a.s[k]][k+2-a.lb[k]][:1].isupper())):continue
        end[i]=V[k+1:k+4]
    dots=end[:,0,:192]@ref.T
    active=(dots.max(1)>.95)&(np.abs(dots[:,0]-dots[:,1])>.05)
    perspective=dots.argmax(1).astype('i')
    # Partial physical paths in an explicit two-party prepositional construction.
    # This convention is imposed, not learned. Never expose word indices or gold roles.
    path=np.stack([end[:,1],msg['core'][:,3]],1)
    path[perspective==1]=path[perspective==1,::-1]
    path[~active]=0
    save('edge',path=path,perspective=perspective,active=active,marker=end[:,0],time=end[:,2],scores=dots)

bind('panel',read(1534,'source'),Evidence(dict(load(1536,'panel')),cls),dict(load(1536,'links')))
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
