"""V1388. Evaluate the independent frozen decoder with numeric relation interventions."""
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
    assert free>105*2**30+26*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==60 and plan['solve_cap']==0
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
def decode(i,name):
    z=dict(load(i,name+'_semantic'));style=dict(load(i,name+'_style'))
    level=load(i,name+'_operator')['level']
    raw=read_all(z,style,load,read,guard,tick)['plain']
    tick()
    return attach(z,raw,level)

def trial(i,name):
    y=decode(i,name);record(name,dict(plain=y))
    if name in ('dev','transfer'):
        X={'plain':y};z=dict(load(i,name+'_semantic'))
        from phrase_ed_v1268 import readout
        from attachment_ed_v1277 import design
        q=dict(load(i,name+'_trusted_scene'));q['X']=None;q['missing']=None
        tick(3);idx=z['offset'][:-1];P=z['P'][:,:192]
        out=readout(z,q,load,read,guard)
        features=np.stack([P[idx+1],P[idx+2],q['P'][:,0,:192],q['P'][:,2,:192]],axis=1)
        scores=design(features.astype('d'))['joint']@load(1277,'binding')['joint']
        assert np.isfinite(scores).all()
        save(name+'_host',score=scores)
        post=load(i,name+'_accept')['post']
        full=[x if not use else x+' '+item['text'] if x and item['text'] else None for x,item,use in zip(X['plain']['out'],out,post,strict=True)]
        record(name+'_adj',dict(adj=out,plain=full))
    t=dict(load(i,name+'_edges'));assert set(t)=={'nodes','V'}
    B=load(1369,'detector')['basis'];names=read(1369,'vocab')
    assert np.isfinite(t['V']).all()and t['V'].shape==(len(t['nodes']),192)
    def glue(edges,V):
        tick()
        g=V@B.T
        labels=[names[k] if v>.99 else None for k,v in zip(g.argmax(1),g.max(1))]
        def surface(a,b,m):
            l,r=y['out'][a],y['out'][b]
            return ' '.join([l,m,r]) if l and m and r else None
        return dict(operator=labels,language=[surface(a,b,m)for (a,b),m in zip(edges,labels)])
    u=t['V'];out={}
    out['normal']=glue(t['nodes'],u)
    out['swap']=glue(t['nodes'][:,::-1],u)
    out['zero']=glue(t['nodes'],np.zeros_like(u))
    # Change only the connective, leaving both propositions fixed.
    out['rotate']=glue(t['nodes'],np.roll(u,1,axis=0))
    record(name+'_linked',out)
trial(1387,'dev')
trial(1387,'transfer')
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
