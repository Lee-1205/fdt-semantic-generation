"""V1315. Repaired normalized readouts on two observed time panels. Intervention after numerical shift."""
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
    assert free>108*2**30+6*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==18 and plan['solve_cap']==0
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
from operators_ed_v1220 import decode
from lexeme_ed_v1224 import project_weak,realize
from phrase_ed_v1268 import readout,lexical
stats={}
for name,ver in [('time',1314),('ahead',1314)]:
    z=dict(load(ver,name+'_trusted_packet'));q=dict(load(ver,name+'_trusted_scene'))
    q['X']=None;q['missing']=None
    a=dict(load(1314,name+'_amount'))
    if name in ('time','ahead'):
        tick(4);b=dict(decode(z,load,read,guard));words,_=project_weak(z,load,read,guard)
        core=realize(z,b['relation'],words)['out'];adj=readout(z,q,load,read,guard)
    tick()
    u=lexical(dict(z,P=a['P'].reshape(-1,241),backup=a['backup'].reshape(-1,192)),load,read,guard)
    def before(x,y):
        if not x or not y:return None
        return x+' , '+y
    def fmt(i,ss):
        c=core[i];text=adj[i]['text']
        if not a['keep'][i]:return c
        if not a['lead'][i]:return c+' '+text if c and text else None
        if not a['live'][i]:return before(text,c)
        return before(' '.join(ss+[text]),c)if text and all(ss)else None
    amounts=[u[2*i:2*i+2]for i in range(len(adj))]
    assert all(a['live'][i]or u0==[None,None]for i,u0 in enumerate(amounts))
    results=dict(core=core,phrases=[y['text']for y in adj],amounts=amounts)
    tick(3)
    results['full']=[fmt(i,y)for i,y in enumerate(amounts)]
    # Re-decode actual shifted amount vectors rather than permuting decoded strings.
    tick()
    rotated=lexical(dict(z,P=np.roll(a['P'],1,0).reshape(-1,241),backup=np.roll(a['backup'],1,0).reshape(-1,192)),load,read,guard)
    results['cycle']=[fmt(i,rotated[i*2:i*2+2])for i in range(len(amounts))]
    results['short']=[before(v['text'],c)if a['lead'][i]else c for i,(v,c)in enumerate(zip(adj,core))]
    stats[name]=dict(rows=len(core),read=sum(int(all(y))for y in amounts))
    record(name,results)
record('report',stats)


assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
