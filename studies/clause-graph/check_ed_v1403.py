"""V1403. Repair modifier scope across fronted clauses and retain particle alternation."""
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
    assert free>105*2**30+20*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==8 and plan['solve_cap']==0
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
from order_ed_v1155 import encode_modes
from grammar_ed_v1187 import encode
from event_ed_v1115 import states
import torch
torch.set_num_threads(1)
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as f:bank={k:f[k]for k in ('D','soft','counts','lex')}
B=load(1402,'focus')['B']
def rebind(name,src):
    a=dict(load(1397,name+'_trusted_audit'));info=dict(load(1397,name+'_routing'))
    z=dict(load(1397,name+'_semantic'));style=dict(load(1397,name+'_style'))
    x=dict(load(1400,name+'_audit'));edge=dict(load(1400,name+'_edges'))
    level=load(1397,name+'_operator')['level']
    tick(2);u=states(encode(src,g,bank,index,guard,a['tags']),bank['D'],guard)
    o=z['offset'];at=a['site'];n=len(o)-1
    assert np.array_equal(u['o'],info['o'])
    original=np.repeat(np.arange(n),np.diff(o));owner=original.copy()
    tags=np.array(g['tags'])[a['tags']]
    kind=z['kind'].copy()
    intro=np.zeros(len(kind),bool)
    # Grammatical category with two forms. Only the phrase placement survives.
    post=(kind==20)&(at>at[o[owner]+2])
    tick()
    for (l,r),f,(ll,rr,m) in zip(edge['nodes'],edge['front'],x['ids'][x['chosen']],strict=True):
        assert l==ll and r==rr
        if not f:continue
        left,right=a['h'][l],a['h'][r]
        if not (m<left[1]<left[2]<left[3]<right[1]<right[2]<right[3]):continue
        for k in range(o[r]+3,o[r+1]):
            if kind[k]!=15 or z['neg'][k] or level[k] or owner[k]!=r:continue
            j=at[k]
            if tags[j] not in ('RB','RBR','RBS'):continue
            if j==m-1:
                intro[k]=True
                if (u['P'][j]@B.T).max()>.99:owner[k]=l
            elif j==left[3]+1 and j+1<right[1] and tags[j+1]==',':
                kind[k]=16;owner[k]=l
    take=np.lexsort((at,kind,owner));off=np.r_[0,np.cumsum(np.bincount(owner,minlength=n))]
    assert np.array_equal(at[take[off[:-1,None]+np.arange(3)]],a['h'][:,1:])
    Z={k:v[take] for k,v in z.items() if k not in ('offset','modes')}
    Z.update(kind=kind[take],offset=off,modes=encode_modes(off,kind[take],at[take],z['neg'][take]))
    affected=np.unique(np.r_[owner[owner!=original],original[owner!=original]])
    unchanged=np.ones(n,bool);unchanged[affected]=False
    Z['modes'][unchanged]=z['modes'][unchanged]
    for j in np.flatnonzero(unchanged):assert np.array_equal(take[off[j]:off[j+1]],np.arange(o[j],o[j+1]))
    tick();save(name+'_semantic',**Z);save(name+'_style',**{k:v[take]for k,v in style.items()})
    save(name+'_grammar',level=level[take],post=post[take],intro=intro[take])
    save(name+'_audit',site=at[take],h=a['h'],adj=a['adj'],original=original[take])
    return dict(moved=int((owner!=original).sum()),post=int(post.sum()),intro=int(intro.sum()))
record('summary',dict(dev=rebind('dev',read(1093,'dev_words')),transfer=rebind('transfer',read(1121,'words'))))
assert not torch.cuda.is_initialized()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')