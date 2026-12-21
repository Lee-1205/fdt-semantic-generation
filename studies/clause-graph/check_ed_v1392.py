"""V1392. Evaluate the independent frozen decoder with numeric relation interventions."""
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
    coord=dict(load(i,name+'_coordinate'));assert set(coord)=={'nodes','V'}
    z=dict(load(i,name+'_semantic'));style=dict(load(i,name+'_style'));level=load(i,name+'_operator')['level']
    B2=load(1390,'basis')['basis'];vocab=read(1390,'list')['names']
    chk=coord['V']@B2.T
    extra=[vocab[k]if mx>.99 else None for k,mx in zip(chk.argmax(1),chk.max(1))]
    nxt={};parents=set()
    for edges,labels in [(t['nodes'],out['normal']['operator']),(coord['nodes'],extra)]:
        for (a,b),word in zip(edges,labels,strict=True):
            assert a<b and a not in nxt and b not in parents
            nxt[a]=(b,word);parents.add(b)
    def render(sent):
        chains=[];seen=set()
        for node in range(len(sent)):
            if node in parents:continue
            pieces=[sent[node]];ids=[node];seen.add(node)
            while node in nxt:
                node,w=nxt[node];pieces+=[w,sent[node]]
                assert node not in seen
                seen.add(node);ids.append(int(node))
            text=' '.join(pieces) if all(pieces)else None
            chains.append([ids,text])
        assert len(seen)==len(sent)
        return chains
    # Swap people when both roles are proper names. Independently rotate all
    # object quantity memberships. Only role type and learned tags are read.
    P=z['P'].copy();backup=z['backup'].copy();idx=z['offset'][:-1]
    proper=P[:,192+read(1094,'grammar')['tags'].index('NNP')]>0
    at=idx[proper[idx]&proper[idx+2]]
    Q=np.flatnonzero(z['kind']==25)
    for M in (P,backup):
        M[at],M[at+2]=M[at+2].copy(),M[at].copy()
        M[Q]=np.roll(M[Q],1,axis=0)
    variant=dict(z,P=P,backup=backup)
    raw=read_all(variant,style,load,read,guard,tick)['plain']
    alt=attach(variant,raw,level);tick(2)
    record(name+'_chains',dict(labels=extra,normal=render(y['out']),changed=render(alt['out']),changed_events=alt['out'],subjects=len(at),numbers=len(Q)))
trial(1391,'first')
trial(1391,'second')
trial(1391,'third')
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
