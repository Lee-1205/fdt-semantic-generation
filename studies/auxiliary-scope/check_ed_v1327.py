"""V1327. Numeric readout of auxiliary chain operator with omitted and inverted controls. Independent optional adjunct readout."""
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
    assert free>108*2**30+32*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==51 and plan['solve_cap']==0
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
from concord_ed_v1321 import read_all,restore
def trial(name):
    z=dict(load(1326,name+'_semantic'));style=dict(load(1326,name+'_style'))
    X=read_all(z,style,load,read,guard,tick)
    short=style['short'];tiny=style['tiny']
    y=X['old_out'];table=dict(load(1317,'table'));rules=read(1317,'reader')
    P=z['P'];kind=z['kind'];aux=kind==13
    def code(k):return table['root'][rules['root'].index(k)]
    def tag(k):return rules['tags'].index(k)
    # All matching finite auxiliaries in all events, without sentence indices.
    B=P.copy();mask=np.zeros(len(P),bool)
    for left,lt,right,rt in [('will','MD','would','MD'),('be','VBP','be','VBD'),('have','VBP','have','VBD')]:
        m=aux & (P[:,:192]@code(left)>.99)&(P[:,192+tag(lt)]==1)
        assert not (mask&m).any()
        mask|=m
        B[m,:192]=code(right);B[m,192:]=0;B[m,192+tag(rt)]=1
    tick(2)
    X['silent']=restore(z,y,short&False,tiny,table,rules,'plain')
    X['shift']=restore(dict(z,P=B),y,short,tiny,table,rules,'expanded')
    save(name+'_change',mask=mask)
    from operator_ed_v1327 import attach
    level=load(1326,name+'_operator')['level']
    tick(7);X['no_level']=X['plain']
    X['reverse_level']=attach(z,X['plain'],level,True)
    for mode in ('plain','silent','expanded','shift','flat','personal'):
        X[mode]=attach(z,X[mode],level)
    record(name,X)
    if name in ('dev','transfer'):
        from phrase_ed_v1268 import readout
        from attachment_ed_v1277 import design
        q=dict(load(1326,name+'_trusted_scene'));q['X']=None;q['missing']=None
        tick(3);idx=z['offset'][:-1];P=z['P'][:,:192]
        out=readout(z,q,load,read,guard)
        features=np.stack([P[idx+1],P[idx+2],q['P'][:,0,:192],q['P'][:,2,:192]],axis=1)
        scores=design(features.astype('d'))['joint']@load(1277,'binding')['joint']
        assert np.isfinite(scores).all()
        save(name+'_host',score=scores)
        post=load(1326,name+'_accept')['post']
        full=[x if not use else x+' '+item['text'] if x and item['text'] else None for x,item,use in zip(X['plain']['out'],out,post,strict=True)]
        record(name+'_adj',dict(adj=out,plain=full))
    return dict(shift=int(mask.sum()),events=len(y['out']))
record('report',{name:trial(name)for name in ['dev','transfer','pair']})

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
