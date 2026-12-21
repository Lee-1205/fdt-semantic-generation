"""V1423. Decode blinded numeric packets; compare parent and child readouts and causal interventions."""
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
    assert free>105*2**30+18*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==168 and plan['solve_cap']==0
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
from clause_ed_v1423 import join,extend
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
    z=dict(load(v,n+'_semantic'));style=dict(load(v,n+'_style'))
    lt=load(v,n+('_grammar'if v==1403 else '_operator'))['level']
    assert set(style)=={'short','tiny'}
    y=attach(z,read_all(z,style,load,read,guard,tick)['plain'],lt)
    if v==1403:
        c=load(1405,n+'_components')
        y=realize(z,y,components(c['vec'],c['mark']))
    t=dict(load(1422,n+'_scope'));m=dict(load(1422,n+'_parent'))
    result=extend(z,y,t,m,load,read,tick)
    result['unlinked']=y['out']
    if n=='probe':
        base=decode(z,y,dict(load(1422,n+'_simple')),load,read,tick)
        result['prior']=base['normal']
        time=dict(load(v,n+'_edges'));coord=dict(load(v,n+'_coordinate'))
        assert set(time)==set(coord)=={'nodes','V'}
        V=load(1369,'detector')['basis'];names=read(1369,'vocab')
        key=labels(time['V'],V,names)
        other=labels(coord['V'],load(1390,'basis')['basis'],read(1390,'list')['names'])
        fixed=[(time['nodes'],key),(coord['nodes'],other)]
        result['old_chains']=join(result['prior'],fixed)
        fixed.append((m['nodes'],result['boundary']))
        result['chains']=join(result['normal'],fixed)
        result['no_time']=join(result['normal'],[(time['nodes'],labels(time['V']*0,V,names))]+fixed[1:])
        result['rotated']=join(result['normal'],[(time['nodes'],labels(np.roll(time['V'],1,0),V,names))]+fixed[1:])
        # Intervene before lexical realization on the two proper arguments and cardinal channels.
        idx=z['offset'][:-1];mask=z['P'][:,192+g['tags'].index('NNP')]>0
        who=idx[mask[idx]&mask[idx+2]];num=np.flatnonzero(z['kind']==25)
        new={k:v.copy()for k,v in z.items()}
        for arr in (new['P'],new['backup']):
            arr[who],arr[who+2]=arr[who+2].copy(),arr[who].copy()
            arr[num]=np.roll(arr[num],1,axis=0)
        variant=attach(new,read_all(new,style,load,read,guard,tick)['plain'],lt)
        change=decode(new,variant,t,load,read,tick)
        result['altered']=change['normal']
        result['edits']=[len(who),len(num)]
    tick()
    record(n,result)
for n,v in [('scope',1412),('probe',1418),('dev',1403),('transfer',1403)]:trial(n,v)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
